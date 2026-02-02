import pandas as pd
import os
import re
import ast
from collections import deque
from typing import Iterable
from math import isfinite
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import stanza
from conllu import parse_incr
from ripser import ripser
from conllu import parse_incr


def score_tse(model, fn: str):
    tse_df = pd.read_csv(fn, sep='\t')

    tse_df["sen_prob"] = pd.Series(dtype=object).astype(object)
    tse_df["wrong_prob"] = pd.Series(dtype=object).astype(object)

    max_length = None  # ilm_model.model.transformer.config.n_ctx

    for idx, row in tse_df.iterrows():
        sen_prob, wrong_prob = score_pair(model, row.sen, row.wrong_sen, max_length)

        sen_nll = -sen_prob.sum().item()
        wrong_nll = -wrong_prob.sum().item()

        tse_df.at[idx, "sen_prob"] = sen_prob.tolist()
        tse_df.at[idx, "wrong_prob"] = wrong_prob.tolist()

        tse_df.loc[idx, "sen_nll"] = sen_nll
        tse_df.loc[idx, "wrong_nll"] = wrong_nll
        tse_df.loc[idx, "delta"] = wrong_nll - sen_nll

    return tse_df


def score_pair(ilm_model, sen, wrong_sen, max_length):
    sen_len = len(ilm_model.tokenizer.tokenize(sen))
    wrong_sen_len = len(ilm_model.tokenizer.tokenize(wrong_sen))

    if (max_length is not None) and ((sen_len >= max_length) or (wrong_sen_len >= max_length)):
        return 0., 0.

    stimuli = [sen, wrong_sen]

    return ilm_model.sequence_score(stimuli, reduction=lambda x: x)


def _word_spans(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _token_word_indices(
    offsets: List[Tuple[int, int]],
    spans: List[Tuple[int, int]],
) -> List[Optional[int]]:
    word_indices: List[Optional[int]] = []
    for start, end in offsets:
        if start == end == 0:
            word_indices.append(None)
            continue
        word_idx = None
        for i, (w_start, w_end) in enumerate(spans):
            if start >= w_start and start < w_end:
                word_idx = i
                break
        word_indices.append(word_idx)
    return word_indices


def _inverse_distance_weights(word_indices: List[Optional[int]], head_idx: int) -> List[float]:
    weights: List[float] = []
    for idx in word_indices:
        if idx is None:
            weights.append(0.0)
        else:
            weights.append(1.0 / (abs(idx - head_idx) + 1))
    return weights


_PARSER_CACHE: Dict[Tuple[str, str], stanza.Pipeline] = {}
_PARSE_CACHE: Dict[
    Tuple[str, str],
    Optional[
        Tuple[
            List[Tuple[int, int]],
            Dict[int, int],
            Dict[int, Optional[int]],
            Dict[int, Set[int]],
            Dict[int, Set[int]],
        ]
    ],
] = {}
_TREEBANK_CACHE: Dict[Tuple[str, str], Dict[str, object]] = {}


def _get_stanza_pipeline(lang: str, processors: str, download: bool) -> stanza.Pipeline:
    key = (lang, processors)
    if key in _PARSER_CACHE:
        return _PARSER_CACHE[key]

    if download:
        stanza.download(lang, processors=processors, verbose=False)

    pipeline = stanza.Pipeline(lang=lang, processors=processors, tokenize_no_ssplit=True, verbose=False)
    _PARSER_CACHE[key] = pipeline
    return pipeline


def _sentence_graph_distances(
    sentence: str,
    head_idx: int,
    stanza_lang: str,
    download: bool,
    processors: str = "tokenize,pos,lemma,depparse",
) -> Optional[
    Tuple[
        List[Tuple[int, int]],
        Dict[int, int],
        Dict[int, Optional[int]],
        Dict[int, Set[int]],
        Dict[int, Set[int]],
    ]
]:
    cache_key = (stanza_lang, sentence)
    if cache_key in _PARSE_CACHE:
        return _PARSE_CACHE[cache_key]

    pipeline = _get_stanza_pipeline(stanza_lang, processors=processors, download=download)
    doc = pipeline(sentence)
    if not doc.sentences:
        _PARSE_CACHE[cache_key] = None
        return None

    sent = doc.sentences[0]
    words = sent.words
    if not words:
        _PARSE_CACHE[cache_key] = None
        return None

    spans = _word_spans(sentence)
    word_to_ws: Dict[int, Optional[int]] = {}
    for w in words:
        ws_idx = None
        if w.start_char is not None and w.end_char is not None:
            for i, (s, e) in enumerate(spans):
                if w.start_char >= s and w.start_char < e:
                    ws_idx = i
                    break
        word_to_ws[w.id] = ws_idx

    # Build undirected graph from dependency edges
    adj: Dict[int, Set[int]] = {w.id: set() for w in words}
    head_to_children: Dict[int, Set[int]] = {w.id: set() for w in words}
    for w in words:
        if w.head and w.head != 0:
            adj[w.id].add(w.head)
            adj[w.head].add(w.id)
            head_to_children[w.head].add(w.id)

    # Map whitespace index to candidate word ids
    ws_to_word_ids: Dict[int, List[int]] = {}
    for wid, ws_idx in word_to_ws.items():
        if ws_idx is None:
            continue
        ws_to_word_ids.setdefault(ws_idx, []).append(wid)

    # Find head word ids for the whitespace head_idx
    head_word_ids = ws_to_word_ids.get(head_idx, [])
    if not head_word_ids:
        _PARSE_CACHE[cache_key] = None
        return None

    # BFS from the closest head word
    distances: Dict[int, int] = {}
    queue = deque()
    for hid in head_word_ids:
        distances[hid] = 0
        queue.append(hid)

    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in distances:
                distances[nxt] = distances[cur] + 1
                queue.append(nxt)

    _PARSE_CACHE[cache_key] = (spans, distances, word_to_ws, adj, head_to_children)
    return _PARSE_CACHE[cache_key]


def _weighted_nll(
    ilm_model,
    sentence: str,
    head_idx: Optional[int],
    max_length: Optional[int] = None,
) -> float:
    if head_idx is None:
        return None

    if (max_length is not None) and (len(ilm_model.tokenizer.tokenize(sentence)) >= max_length):
        return None

    tokens = ilm_model.tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = tokens.get("offset_mapping")
    if offsets is None:
        return None

    spans = _word_spans(sentence)
    word_indices = _token_word_indices(offsets, spans)
    weights = _inverse_distance_weights(word_indices, head_idx)

    # Get per-token log-probs
    log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
    if len(log_probs) == len(weights) - 1:
        # minicons returns next-token scores; align by dropping first token weight
        weights = weights[1:]
    elif len(log_probs) != len(weights):
        return None

    weighted_log_prob = sum(w * lp for w, lp in zip(weights, log_probs))
    return -float(weighted_log_prob)


def _build_graph_from_dataset(
    sentence: str,
    head_idx: int,
    child_idx: int,
    attractors_str: str,
) -> Optional[Tuple[List[Tuple[int, int]], Dict[int, int], Dict[int, Set[int]], Dict[int, Set[int]]]]:
    """Build dependency graph from dataset fields (attractors + head/child relation)."""
    spans = _word_spans(sentence)
    words = sentence.split()

    if head_idx is None or child_idx is None:
        return None

    # Build adjacency list: word_idx -> set of neighbor_word_indices
    adj: Dict[int, Set[int]] = {i: set() for i in range(len(words))}
    head_to_children: Dict[int, Set[int]] = {i: set() for i in range(len(words))}

    # Add main dependency relation
    if 0 <= head_idx < len(words) and 0 <= child_idx < len(words):
        adj[head_idx].add(child_idx)
        adj[child_idx].add(head_idx)
        head_to_children[head_idx].add(child_idx)

    # Parse attractors and add their dependency edges
    if attractors_str and attractors_str != "[]":
        try:
            attractors = (
                ast.literal_eval(attractors_str)
                if isinstance(attractors_str, str)
                else attractors_str
            )
            if isinstance(attractors, list):
                for attr in attractors:
                    if not isinstance(attr, dict):
                        continue
                    attr_form = attr.get("form", "").lower()
                    attr_head = attr.get("head")

                    # Find word index for this attractor by matching form
                    attr_word_idx = None
                    for i, word in enumerate(words):
                        word_l = word.lower()
                        if word_l == attr_form or word_l.startswith(attr_form) or attr_form.startswith(word_l):
                            attr_word_idx = i
                            break

                    if attr_word_idx is None:
                        continue

                    # Find head word index
                    head_word_idx = None
                    if attr_head is not None:
                        if attr_head == 0:
                            head_word_idx = head_idx
                        else:
                            head_word_idx = head_idx

                    if head_word_idx is not None and 0 <= head_word_idx < len(words):
                        adj[attr_word_idx].add(head_word_idx)
                        adj[head_word_idx].add(attr_word_idx)
                        head_to_children[head_word_idx].add(attr_word_idx)
        except (ValueError, SyntaxError, KeyError):
            pass

    # BFS from head_idx to compute distances
    distances: Dict[int, int] = {}
    queue = deque([head_idx])
    distances[head_idx] = 0

    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, set()):
            if nxt not in distances:
                distances[nxt] = distances[cur] + 1
                queue.append(nxt)

    return spans, distances, adj, head_to_children


def _weighted_nll_graph_from_dataset(
    ilm_model,
    sentence: str,
    head_idx: Optional[int],
    child_idx: Optional[int],
    attractors_str: str,
    max_length: Optional[int] = None,
) -> Optional[float]:
    """Use dataset's own dependency info to build graph."""
    if head_idx is None:
        return None

    if (max_length is not None) and (len(ilm_model.tokenizer.tokenize(sentence)) >= max_length):
        return None

    parsed = _build_graph_from_dataset(sentence, head_idx, child_idx or head_idx, attractors_str or "[]")
    if parsed is None:
        return None
    spans, distances, _adj, _head_to_children = parsed

    tokens = ilm_model.tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = tokens.get("offset_mapping")
    if offsets is None:
        return None

    word_indices = _token_word_indices(offsets, spans)

    # Map word indices to graph distances
    weights: List[float] = []
    for idx in word_indices:
        if idx is None:
            weights.append(0.0)
        else:
            dist = distances.get(idx)
            if dist is None:
                # If word not in graph, use large distance
                weights.append(0.0)
            else:
                weights.append(1.0 / (dist + 1))

    log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
    if len(log_probs) == len(weights) - 1:
        weights = weights[1:]
    elif len(log_probs) != len(weights):
        return None

    weight_sum = sum(weights)
    if weight_sum == 0:
        return None
    weighted_log_prob = sum(w * lp for w, lp in zip(weights, log_probs)) / weight_sum
    return -float(weighted_log_prob)


def _weighted_nll_graph(
    ilm_model,
    sentence: str,
    head_idx: Optional[int],
    stanza_lang: str,
    download: bool,
    max_length: Optional[int] = None,
) -> Optional[float]:
    if head_idx is None:
        return None

    if (max_length is not None) and (len(ilm_model.tokenizer.tokenize(sentence)) >= max_length):
        return None

    parsed = _sentence_graph_distances(sentence, head_idx, stanza_lang, download=download)
    if parsed is None:
        return None
    spans, distances, word_to_ws, _adj, _head_to_children = parsed

    tokens = ilm_model.tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = tokens.get("offset_mapping")
    if offsets is None:
        return None

    word_indices = _token_word_indices(offsets, spans)

    # Build a distance map for whitespace indices
    # Use the minimum distance among words that align to the same whitespace token
    ws_dist: Dict[int, Optional[int]] = {i: None for i in range(len(spans))}
    for wid, dist in distances.items():
        ws_idx = word_to_ws.get(wid)
        if ws_idx is None:
            continue
        current = ws_dist.get(ws_idx)
        if current is None or dist < current:
            ws_dist[ws_idx] = dist

    weights: List[float] = []
    for idx in word_indices:
        if idx is None:
            weights.append(0.0)
        else:
            dist = ws_dist.get(idx)
            if dist is None:
                weights.append(0.0)
            else:
                weights.append(1.0 / (dist + 1))

    log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
    if len(log_probs) == len(weights) - 1:
        weights = weights[1:]
    elif len(log_probs) != len(weights):
        return None

    weighted_log_prob = sum(w * lp for w, lp in zip(weights, log_probs))
    return -float(weighted_log_prob)


def _graph_to_ws(adj: Dict[int, Set[int]], word_to_ws: Dict[int, Optional[int]]) -> Dict[int, Set[int]]:
    ws_adj: Dict[int, Set[int]] = {}
    for u, nbrs in adj.items():
        ws_u = word_to_ws.get(u)
        if ws_u is None:
            continue
        ws_adj.setdefault(ws_u, set())
        for v in nbrs:
            ws_v = word_to_ws.get(v)
            if ws_v is None or ws_v == ws_u:
                continue
            ws_adj.setdefault(ws_v, set())
            ws_adj[ws_u].add(ws_v)
            ws_adj[ws_v].add(ws_u)
    return ws_adj


def _head_children_to_ws(
    head_to_children: Dict[int, Set[int]],
    word_to_ws: Dict[int, Optional[int]],
) -> Dict[int, Set[int]]:
    ws_map: Dict[int, Set[int]] = {}
    for head, children in head_to_children.items():
        ws_head = word_to_ws.get(head)
        if ws_head is None:
            continue
        ws_children = set()
        for child in children:
            ws_child = word_to_ws.get(child)
            if ws_child is not None and ws_child != ws_head:
                ws_children.add(ws_child)
        if ws_children:
            ws_map.setdefault(ws_head, set()).update(ws_children)
    return ws_map


def _add_sibling_cliques(adj: Dict[int, Set[int]], head_to_children: Dict[int, Set[int]]) -> None:
    for _head, children in head_to_children.items():
        children_list = sorted(children)
        for i, u in enumerate(children_list):
            for v in children_list[i + 1:]:
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)


def _hyperedges_from_head_children(head_to_children: Dict[int, Set[int]]) -> List[Set[int]]:
    hyperedges: List[Set[int]] = []
    for head, children in head_to_children.items():
        if not children:
            continue
        edge = {head} | set(children)
        if len(edge) >= 2:
            hyperedges.append(edge)
    return hyperedges


def _ud_tokens_to_head_children(tokens: List[dict]) -> Dict[int, Set[int]]:
    id_to_idx = {tok.get("id"): i for i, tok in enumerate(tokens) if isinstance(tok.get("id"), int)}
    head_to_children: Dict[int, Set[int]] = {i: set() for i in range(len(id_to_idx))}
    for tok in tokens:
        head = tok.get("head")
        if isinstance(head, int) and head in id_to_idx:
            child_idx = id_to_idx.get(tok.get("id"))
            head_idx = id_to_idx.get(head)
            if child_idx is not None and head_idx is not None:
                head_to_children[head_idx].add(child_idx)
    return head_to_children


def _hyperedges_from_head_children_ws(
    head_to_children: Dict[int, Set[int]],
    word_to_ws: Dict[int, Optional[int]],
) -> List[Set[int]]:
    hyperedges: List[Set[int]] = []
    for head, children in head_to_children.items():
        ws_head = word_to_ws.get(head)
        if ws_head is None:
            continue
        ws_children = {word_to_ws.get(child) for child in children}
        ws_children.discard(None)
        edge = {ws_head} | ws_children
        if len(edge) >= 2:
            hyperedges.append(edge)
    return hyperedges


def _hypergraph_clique_adj(hyperedges: List[Set[int]], num_nodes: int) -> Dict[int, Set[int]]:
    adj: Dict[int, Set[int]] = {i: set() for i in range(num_nodes)}
    for edge in hyperedges:
        edge_list = sorted(edge)
        for i, u in enumerate(edge_list):
            for v in edge_list[i + 1:]:
                adj[u].add(v)
                adj[v].add(u)
    return adj


def _word_at_index(text: str, idx: Optional[int]) -> Optional[str]:
    if idx is None:
        return None
    spans = _word_spans(text)
    if idx < 0 or idx >= len(spans):
        return None
    start, end = spans[idx]
    return text[start:end]


_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)


def _normalize_token(token: str) -> str:
    token = _PUNCT_RE.sub("", token.lower())
    return token


def _align_ud_tokens_mapping(
    text: str,
    token_forms: List[str],
    override_idx: Optional[int] = None,
    override_form: Optional[str] = None,
    max_cost: int = 12,
) -> Optional[Tuple[List[Tuple[int, int]], List[Optional[int]]]]:
    spans = _word_spans(text)
    ws_tokens = [text[s:e] for s, e in spans]

    ud_tokens = list(token_forms)
    if override_idx is not None and override_form and 0 <= override_idx < len(ud_tokens):
        ud_tokens[override_idx] = override_form

    n, m = len(ud_tokens), len(ws_tokens)
    dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0

    for i in range(n + 1):
        for j in range(m + 1):
            cur = dp[i][j]
            if cur == float("inf"):
                continue
            if i < n and j < m:
                cost = 0 if _normalize_token(ud_tokens[i]) == _normalize_token(ws_tokens[j]) else 1
                if cur + cost < dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = cur + cost
                    back[i + 1][j + 1] = ("diag", i, j)
            if j < m:
                if cur + 1 < dp[i][j + 1]:
                    dp[i][j + 1] = cur + 1
                    back[i][j + 1] = ("ins", i, j)
            if i < n:
                if cur + 1 < dp[i + 1][j]:
                    dp[i + 1][j] = cur + 1
                    back[i + 1][j] = ("del", i, j)

    if dp[n][m] > max_cost:
        return None

    mapping: List[Optional[int]] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        step = back[i][j]
        if step is None:
            return None
        kind, pi, pj = step
        if kind == "diag":
            mapping[pi] = pj
            i, j = pi, pj
        elif kind == "ins":
            i, j = pi, pj
        else:
            # deletion (skip UD token)
            mapping[pi] = None
            i, j = pi, pj

    if all(idx is None for idx in mapping):
        return None
    return spans, mapping


def _load_ud_sentence(
    treebank_dir: str,
    treebank_relpath: str,
    sent_id: str,
) -> Optional[object]:
    key = (treebank_dir, treebank_relpath)
    if key not in _TREEBANK_CACHE:
        path = os.path.join(treebank_dir, treebank_relpath)
        if not os.path.exists(path):
            return None
        sent_map: Dict[str, object] = {}
        with open(path, "r", encoding="utf-8") as f:
            for sent in parse_incr(f):
                sid = sent.metadata.get("sent_id")
                if sid:
                    sent_map[sid] = sent
        _TREEBANK_CACHE[key] = sent_map
    return _TREEBANK_CACHE[key].get(sent_id)


def _hyperedges_from_ud_treebank(
    text: str,
    treebank_dir: str,
    treebank_relpath: str,
    sent_id: str,
    override_idx: Optional[int] = None,
    override_form: Optional[str] = None,
) -> Optional[Tuple[List[Tuple[int, int]], List[Set[int]]]]:
    sent = _load_ud_sentence(treebank_dir, treebank_relpath, sent_id)
    if sent is None:
        return None

    tokens = [tok for tok in sent if isinstance(tok.get("id"), int)]
    if not tokens:
        return None

    token_forms = [tok.get("form") for tok in tokens]
    aligned = _align_ud_tokens_mapping(
        text,
        token_forms,
        override_idx=override_idx,
        override_form=override_form,
    )
    if aligned is None:
        return None
    spans, mapping = aligned

    id_to_idx = {tok.get("id"): i for i, tok in enumerate(tokens)}
    head_to_children: Dict[int, Set[int]] = {i: set() for i in range(len(tokens))}
    for tok in tokens:
        head = tok.get("head")
        if head and head in id_to_idx:
            child_idx = id_to_idx[tok.get("id")]
            head_idx = id_to_idx[head]
            head_to_children[head_idx].add(child_idx)

    hyperedges: List[Set[int]] = []
    for head, children in head_to_children.items():
        ws_head = mapping[head] if head < len(mapping) else None
        if ws_head is None:
            continue
        ws_children = set()
        for child in children:
            ws_child = mapping[child] if child < len(mapping) else None
            if ws_child is not None:
                ws_children.add(ws_child)
        edge = {ws_head} | ws_children
        if len(edge) >= 2:
            hyperedges.append(edge)

    return spans, hyperedges


def _shortest_path_matrix(adj: Dict[int, Set[int]]) -> Tuple[List[int], List[List[float]]]:
    nodes = sorted(adj.keys())
    idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    dist = [[float("inf")] * n for _ in range(n)]
    max_dist = 0

    for node in nodes:
        i = idx[node]
        dist[i][i] = 0
        queue = deque([node])
        seen = {node}
        depth = {node: 0}

        while queue:
            cur = queue.popleft()
            for nxt in adj.get(cur, set()):
                if nxt not in seen:
                    seen.add(nxt)
                    depth[nxt] = depth[cur] + 1
                    max_dist = max(max_dist, depth[nxt])
                    queue.append(nxt)
            j = idx[cur]
            dist[i][j] = depth[cur]

    if max_dist == 0:
        max_dist = 1

    large = max_dist + 1
    for i in range(n):
        for j in range(n):
            if not isfinite(dist[i][j]):
                dist[i][j] = large

    return nodes, dist


def _total_persistence(adj: Dict[int, Set[int]], homology_dim: int) -> float:
    if len(adj) < 2:
        return 0.0
    _nodes, dist = _shortest_path_matrix(adj)
    dist = np.array(dist, dtype=float)
    result = ripser(dist, distance_matrix=True, maxdim=homology_dim)
    diagrams = result.get("dgms", [])
    if homology_dim >= len(diagrams):
        return 0.0
    dgm = diagrams[homology_dim]
    total = 0.0
    for birth, death in dgm:
        if isfinite(death):
            total += float(death - birth)
    return total


def _node_persistence_weights(
    adj: Dict[int, Set[int]],
    homology_dim: int,
) -> Dict[int, float]:
    weights: Dict[int, float] = {}
    for node, neighbors in adj.items():
        sub_nodes = {node} | set(neighbors)
        if len(sub_nodes) < 2:
            weights[node] = 0.0
            continue
        sub_adj: Dict[int, Set[int]] = {}
        for n in sub_nodes:
            sub_adj[n] = adj.get(n, set()).intersection(sub_nodes)
        weights[node] = _total_persistence(sub_adj, homology_dim)
    return weights


def _clique_counts(adj: Dict[int, Set[int]], simplex_dim: int) -> Dict[int, int]:
    counts: Dict[int, int] = {u: 0 for u in adj.keys()}
    nodes = sorted(adj.keys())

    if simplex_dim == 2:
        for u in nodes:
            for v in sorted(n for n in adj[u] if n > u):
                common = adj[u].intersection(adj[v])
                for w in sorted(n for n in common if n > v):
                    counts[u] += 1
                    counts[v] += 1
                    counts[w] += 1
        return counts

    if simplex_dim == 3:
        for u in nodes:
            for v in sorted(n for n in adj[u] if n > u):
                common_uv = adj[u].intersection(adj[v])
                for w in sorted(n for n in common_uv if n > v):
                    common_uvw = common_uv.intersection(adj[w])
                    for x in sorted(n for n in common_uvw if n > w):
                        counts[u] += 1
                        counts[v] += 1
                        counts[w] += 1
                        counts[x] += 1
        return counts

    return counts


def _weighted_nll_simplicial(
    ilm_model,
    sentence: str,
    head_idx: Optional[int],
    child_idx: Optional[int],
    attractors_str: str,
    stanza_lang: Optional[str],
    download: bool,
    topology_source: str,
    simplex_dim: int,
    alpha: float,
    topology_enrich: str,
    max_length: Optional[int] = None,
) -> Optional[float]:
    if (max_length is not None) and (len(ilm_model.tokenizer.tokenize(sentence)) >= max_length):
        return None

    spans = None
    ws_adj: Dict[int, Set[int]] = {}

    if topology_source == "dataset":
        if head_idx is None:
            return None
        parsed = _build_graph_from_dataset(sentence, head_idx, child_idx or head_idx, attractors_str or "[]")
        if parsed is None:
            return None
        spans, _distances, adj, head_to_children = parsed
        if topology_enrich == "siblings":
            _add_sibling_cliques(adj, head_to_children)
        ws_adj = adj
    else:
        if head_idx is None or stanza_lang is None:
            return None
        parsed = _sentence_graph_distances(sentence, head_idx, stanza_lang, download=download)
        if parsed is None:
            return None
        spans, _distances, word_to_ws, adj, head_to_children = parsed
        if topology_enrich == "siblings":
            _add_sibling_cliques(adj, head_to_children)
        ws_adj = _graph_to_ws(adj, word_to_ws)

    if spans is None:
        return None

    tokens = ilm_model.tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = tokens.get("offset_mapping")
    if offsets is None:
        return None

    word_indices = _token_word_indices(offsets, spans)
    clique_counts = _clique_counts(ws_adj, simplex_dim)

    weights: List[float] = []
    for idx in word_indices:
        if idx is None:
            weights.append(0.0)
        else:
            count = clique_counts.get(idx, 0)
            weights.append(1.0 + alpha * count)

    log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
    if len(log_probs) == len(weights) - 1:
        weights = weights[1:]
    elif len(log_probs) != len(weights):
        return None

    weighted_log_prob = sum(w * lp for w, lp in zip(weights, log_probs))
    return -float(weighted_log_prob)


def _weighted_nll_persistence(
    ilm_model,
    sentence: str,
    head_idx: Optional[int],
    child_idx: Optional[int],
    attractors_str: str,
    stanza_lang: Optional[str],
    download: bool,
    topology_source: str,
    homology_dim: int,
    alpha: float,
    per_token: bool,
    topology_enrich: str,
    max_length: Optional[int] = None,
) -> Optional[float]:
    if (max_length is not None) and (len(ilm_model.tokenizer.tokenize(sentence)) >= max_length):
        return None

    adj: Dict[int, Set[int]] = {}
    spans = None

    if topology_source == "dataset":
        if head_idx is None:
            return None
        parsed = _build_graph_from_dataset(sentence, head_idx, child_idx or head_idx, attractors_str or "[]")
        if parsed is None:
            return None
        spans, _distances, adj, head_to_children = parsed
        if topology_enrich == "siblings":
            _add_sibling_cliques(adj, head_to_children)
    else:
        if head_idx is None or stanza_lang is None:
            return None
        parsed = _sentence_graph_distances(sentence, head_idx, stanza_lang, download=download)
        if parsed is None:
            return None
        spans, _distances, word_to_ws, adj, head_to_children = parsed
        if topology_enrich == "siblings":
            _add_sibling_cliques(adj, head_to_children)
        adj = _graph_to_ws(adj, word_to_ws)

    if spans is None or not adj:
        return None

    tokens = ilm_model.tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = tokens.get("offset_mapping")
    if offsets is None:
        return None

    word_indices = _token_word_indices(offsets, spans)
    if per_token:
        node_persist = _node_persistence_weights(adj, homology_dim=homology_dim)
        weights = []
        for idx in word_indices:
            if idx is None:
                weights.append(0.0)
            else:
                weights.append(1.0 + alpha * node_persist.get(idx, 0.0))
    else:
        total_persist = _total_persistence(adj, homology_dim=homology_dim)
        weight = 1.0 + alpha * total_persist
        weights = []
        for idx in word_indices:
            if idx is None:
                weights.append(0.0)
            else:
                weights.append(weight)

    log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
    if len(log_probs) == len(weights) - 1:
        weights = weights[1:]
    elif len(log_probs) != len(weights):
        return None

    weighted_log_prob = sum(w * lp for w, lp in zip(weights, log_probs))
    return -float(weighted_log_prob)


def _weighted_nll_persistence_hypergraph(
    ilm_model,
    sentence: str,
    head_idx: Optional[int],
    child_idx: Optional[int],
    attractors_str: str,
    stanza_lang: Optional[str],
    download: bool,
    hypergraph_source: str,
    treebank_dir: Optional[str],
    treebank_relpath: Optional[str],
    sent_id: Optional[str],
    homology_dim: int,
    alpha: float,
    per_token: bool,
    max_length: Optional[int] = None,
) -> Optional[float]:
    if (max_length is not None) and (len(ilm_model.tokenizer.tokenize(sentence)) >= max_length):
        return None

    spans = None
    hyperedges: List[Set[int]] = []

    if hypergraph_source == "dataset":
        if head_idx is None:
            return None
        parsed = _build_graph_from_dataset(sentence, head_idx, child_idx or head_idx, attractors_str or "[]")
        if parsed is None:
            return None
        spans, _distances, _adj, head_to_children = parsed
        hyperedges = _hyperedges_from_head_children(head_to_children)
    elif hypergraph_source == "parser":
        if head_idx is None or stanza_lang is None:
            return None
        parsed = _sentence_graph_distances(sentence, head_idx, stanza_lang, download=download)
        if parsed is None:
            return None
        spans, _distances, word_to_ws, _adj, head_to_children = parsed
        hyperedges = _hyperedges_from_head_children_ws(head_to_children, word_to_ws)
    else:
        if treebank_dir is None or treebank_relpath is None or sent_id is None:
            return None
        sent = _load_ud_sentence(treebank_dir, treebank_relpath, sent_id)
        if sent is None:
            return None
        tokens = [tok for tok in sent if isinstance(tok.get("id"), int)]
        if not tokens:
            return None
        head_to_children = _ud_tokens_to_head_children(tokens)
        hyperedges = _hyperedges_from_head_children(head_to_children)
        if not per_token:
            # Uniform weighting doesn't require token alignment.
            adj = _hypergraph_clique_adj(hyperedges, num_nodes=len(tokens))
            total_persist = _total_persistence(adj, homology_dim=homology_dim)
            log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
            weight = 1.0 + alpha * total_persist
            if len(log_probs) == 0:
                return None
            weighted_log_prob = sum(weight * lp for lp in log_probs) / len(log_probs)
            return -float(weighted_log_prob)

        override_form = _word_at_index(sentence, head_idx)
        parsed = _hyperedges_from_ud_treebank(
            sentence,
            treebank_dir,
            treebank_relpath,
            sent_id,
            override_idx=head_idx,
            override_form=override_form,
        )
        if parsed is None:
            return None
        spans, hyperedges = parsed

    if spans is None:
        return None

    adj = _hypergraph_clique_adj(hyperedges, num_nodes=len(spans))

    tokens = ilm_model.tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = tokens.get("offset_mapping")
    if offsets is None:
        return None

    word_indices = _token_word_indices(offsets, spans)

    if per_token:
        node_persist = _node_persistence_weights(adj, homology_dim=homology_dim)
        weights = []
        for idx in word_indices:
            if idx is None:
                weights.append(0.0)
            else:
                weights.append(1.0 + alpha * node_persist.get(idx, 0.0))
    else:
        total_persist = _total_persistence(adj, homology_dim=homology_dim)
        weight = 1.0 + alpha * total_persist
        weights = []
        for idx in word_indices:
            if idx is None:
                weights.append(0.0)
            else:
                weights.append(weight)

    log_probs = ilm_model.sequence_score([sentence], reduction=lambda x: x)[0]
    if len(log_probs) == len(weights) - 1:
        weights = weights[1:]
    elif len(log_probs) != len(weights):
        return None

    weighted_log_prob = sum(w * lp for w, lp in zip(weights, log_probs))
    return -float(weighted_log_prob)


def score_tse_weighted(
    model,
    fn: str,
    weight_mode: str = "inverse_head_distance",
    stanza_lang: Optional[str] = None,
    download: bool = False,
    simplex_dim: int = 2,
    topology_alpha: float = 1.0,
    topology_source: str = "dataset",
    persistence_dim: int = 1,
    persistence_per_token: bool = False,
    topology_enrich: str = "none",
    hypergraph_source: str = "dataset",
    ud_treebank_dir: Optional[str] = None,
):
    tse_df = pd.read_csv(fn, sep='\t')
    tse_df["sen_wnll"] = pd.Series(dtype=float)
    tse_df["wrong_wnll"] = pd.Series(dtype=float)
    tse_df["wdelta"] = pd.Series(dtype=float)

    max_length = None

    for idx, row in tse_df.iterrows():
        head_idx = row.get("head_idx", None)
        if pd.isna(head_idx):
            head_idx = None
        else:
            head_idx = int(head_idx)

        if weight_mode == "graph_head_distance":
            lang = stanza_lang
            if lang is None:
                iso_map = {
                    "eng": "en",
                    "deu": "de",
                    "fra": "fr",
                    "spa": "es",
                    "ita": "it",
                    "por": "pt",
                    "rus": "ru",
                    "tur": "tr",
                }
                lang = iso_map.get(str(row.get("lang", "")).lower())
            if lang is None:
                continue
            sen_wnll = _weighted_nll_graph(model, row.sen, head_idx, lang, download, max_length)
            wrong_wnll = _weighted_nll_graph(model, row.wrong_sen, head_idx, lang, download, max_length)
        elif weight_mode == "graph_from_dataset":
            # Use dataset's own dependency info (attractors + head/child)
            child_idx = row.get("child_idx", None)
            if pd.isna(child_idx):
                child_idx = None
            else:
                child_idx = int(child_idx)
            attractors = row.get("attractors", "[]")
            if pd.isna(attractors):
                attractors = "[]"
            # Combine all attractors
            congruent = row.get("congruent_attractors", "[]")
            incongruent = row.get("incongruent_attractors", "[]")
            if pd.isna(congruent):
                congruent = "[]"
            if pd.isna(incongruent):
                incongruent = "[]"
            # Merge attractors (simplified - just use main attractors field)
            sen_wnll = _weighted_nll_graph_from_dataset(
                model, row.sen, head_idx, child_idx, attractors, max_length
            )
            wrong_wnll = _weighted_nll_graph_from_dataset(
                model, row.wrong_sen, head_idx, child_idx, attractors, max_length
            )
        elif weight_mode == "simplicial_clique":
            child_idx = row.get("child_idx", None)
            if pd.isna(child_idx):
                child_idx = None
            else:
                child_idx = int(child_idx)
            attractors = row.get("attractors", "[]")
            if pd.isna(attractors):
                attractors = "[]"
            sen_wnll = _weighted_nll_simplicial(
                model,
                row.sen,
                head_idx,
                child_idx,
                attractors,
                stanza_lang,
                download,
                topology_source,
                simplex_dim,
                topology_alpha,
                topology_enrich,
                max_length,
            )
            wrong_wnll = _weighted_nll_simplicial(
                model,
                row.wrong_sen,
                head_idx,
                child_idx,
                attractors,
                stanza_lang,
                download,
                topology_source,
                simplex_dim,
                topology_alpha,
                topology_enrich,
                max_length,
            )
        elif weight_mode == "persistence_vr":
            child_idx = row.get("child_idx", None)
            if pd.isna(child_idx):
                child_idx = None
            else:
                child_idx = int(child_idx)
            attractors = row.get("attractors", "[]")
            if pd.isna(attractors):
                attractors = "[]"
            sen_wnll = _weighted_nll_persistence(
                model,
                row.sen,
                head_idx,
                child_idx,
                attractors,
                stanza_lang,
                download,
                topology_source,
                persistence_dim,
                topology_alpha,
                persistence_per_token,
                topology_enrich,
                max_length,
            )
            wrong_wnll = _weighted_nll_persistence(
                model,
                row.wrong_sen,
                head_idx,
                child_idx,
                attractors,
                stanza_lang,
                download,
                topology_source,
                persistence_dim,
                topology_alpha,
                persistence_per_token,
                topology_enrich,
                max_length,
            )
        elif weight_mode == "persistence_hypergraph":
            child_idx = row.get("child_idx", None)
            if pd.isna(child_idx):
                child_idx = None
            else:
                child_idx = int(child_idx)
            attractors = row.get("attractors", "[]")
            if pd.isna(attractors):
                attractors = "[]"
            treebank_relpath = None
            sent_id = None
            if hypergraph_source == "ud_treebank":
                metadata = row.get("metadata", None)
                if isinstance(metadata, str):
                    try:
                        metadata = ast.literal_eval(metadata)
                    except (ValueError, SyntaxError):
                        metadata = None
                if isinstance(metadata, dict):
                    treebank_relpath = metadata.get("treebank")
                    sent_id = metadata.get("sent_id")
            lang = stanza_lang
            if hypergraph_source == "parser" and lang is None:
                iso_map = {
                    "eng": "en",
                    "deu": "de",
                    "fra": "fr",
                    "spa": "es",
                    "ita": "it",
                    "por": "pt",
                    "rus": "ru",
                    "tur": "tr",
                }
                lang = iso_map.get(str(row.get("lang", "")).lower())
            sen_wnll = _weighted_nll_persistence_hypergraph(
                model,
                row.sen,
                head_idx,
                child_idx,
                attractors,
                lang,
                download,
                hypergraph_source,
                ud_treebank_dir,
                treebank_relpath,
                sent_id,
                persistence_dim,
                topology_alpha,
                persistence_per_token,
                max_length,
            )
            wrong_wnll = _weighted_nll_persistence_hypergraph(
                model,
                row.wrong_sen,
                head_idx,
                child_idx,
                attractors,
                lang,
                download,
                hypergraph_source,
                ud_treebank_dir,
                treebank_relpath,
                sent_id,
                persistence_dim,
                topology_alpha,
                persistence_per_token,
                max_length,
            )
        else:
            sen_wnll = _weighted_nll(model, row.sen, head_idx, max_length)
            wrong_wnll = _weighted_nll(model, row.wrong_sen, head_idx, max_length)

        if sen_wnll is None or wrong_wnll is None:
            continue

        tse_df.loc[idx, "sen_wnll"] = sen_wnll
        tse_df.loc[idx, "wrong_wnll"] = wrong_wnll
        tse_df.loc[idx, "wdelta"] = wrong_wnll - sen_wnll

    return tse_df
