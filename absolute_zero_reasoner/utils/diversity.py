"""Proposer task-diversity metrics: lexical, structural, and TF-IDF-based semantic-proxy axes.

Used to track whether the proposer's generated tasks collapse into repetitive
patterns over training (see RUNBOOK.md Phase 0 / mentor's "Figure 1" ask).
Only needs numpy/scikit-learn beyond the stdlib (both declared in azr_env.yml),
runs on CPU, no GPU memory or disk footprint.

evaluate_diversity() is the only function callers should use directly: every
individual metric is wrapped so a failure on one metric (or one bad batch) never
raises out of this module -- a monitoring add-on must never be able to crash a
multi-hour training run. It also caps batch size and per-snippet length internally
(see _MAX_SNIPPETS / _MAX_TOKENS_PER_SNIPPET) rather than relying on the caller's
batch-size config staying small -- this file's own safety must not depend on an
invariant that lives in a different file.
"""
import ast
import io
import logging
import math
import tokenize as pytokenize
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# Real production batch size is data.train_batch_size=64 (scripts/selfplay/*.sh). These
# caps are a 2x+ margin above that, so they never bind in normal operation -- they exist
# purely so this module can't blow up if that config ever changes, without needing any
# coordination with the trainer file.
_MAX_SNIPPETS = 128
_MAX_TOKENS_PER_SNIPPET = 2000
_TFIDF_NGRAM_RANGE = (3, 5)


def _tokenize_code(code):
    tokens = []
    try:
        for tok in pytokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (
                pytokenize.ENCODING, pytokenize.NEWLINE, pytokenize.NL,
                pytokenize.INDENT, pytokenize.DEDENT, pytokenize.ENDMARKER,
                pytokenize.COMMENT,
            ):
                continue
            tokens.append(tok.string)
    except (pytokenize.TokenError, IndentationError, SyntaxError, ValueError):
        tokens = code.split()
    return tokens[:_MAX_TOKENS_PER_SNIPPET]


def distinct_n(snippets, n=3):
    """Fraction of unique n-grams across all snippets. Surface/lexical repetition check."""
    total, unique = 0, set()
    for snippet in snippets:
        tokens = _tokenize_code(snippet)
        for i in range(len(tokens) - n + 1):
            unique.add(tuple(tokens[i:i + n]))
            total += 1
    return len(unique) / total if total else 0.0


def _ngram_counts(tokens, n):
    counts = Counter()
    for k in range(1, n + 1):
        for j in range(len(tokens) - k + 1):
            counts[tuple(tokens[j:j + k])] += 1
    return counts


def self_bleu(snippets, n=3):
    """Mean n-gram precision of each snippet against all others (BLEU-lite, no brevity
    penalty, no nltk dependency). High score = high mutual redundancy.

    Clips each candidate n-gram count against the MAX count found in any single
    reference document (the standard modified-precision definition) -- an earlier
    version summed counts across all references, which lets common tokens' clip-cap
    inflate with batch size and was proven (via direct testing) to overstate redundancy
    for ordinary shared syntax at realistic batch sizes.

    Per-document n-gram counts are computed once (not once per candidate) so this stays
    close to O(n*L) for the counting step; the O(n^2) part is now just cheap dict
    lookups/comparisons, not re-tokenizing/re-counting.
    """
    if len(snippets) < 2:
        return 0.0
    doc_counts = [_ngram_counts(_tokenize_code(s), n) for s in snippets]
    scores = []
    for i, cand_counts in enumerate(doc_counts):
        cand_total = sum(cand_counts.values())
        if cand_total == 0:
            continue
        max_ref_counts = Counter()
        for j, ref_counts in enumerate(doc_counts):
            if j == i:
                continue
            for g, c in ref_counts.items():
                if c > max_ref_counts.get(g, 0):
                    max_ref_counts[g] = c
        overlap = sum(min(c, max_ref_counts.get(g, 0)) for g, c in cand_counts.items())
        scores.append(overlap / cand_total)
    return float(np.mean(scores)) if scores else 0.0


def ast_bigram_entropy(snippets):
    """Shannon entropy over the DISTRIBUTION OF PER-SNIPPET AST STRUCTURAL FINGERPRINTS
    across the batch, where each snippet's fingerprint is its own (parent_type ->
    child_type) bigram-count profile.

    An earlier version pooled all bigrams from all snippets into one global Counter
    before normalizing -- Shannon entropy of a pooled distribution is invariant to
    uniformly rescaling counts, so duplicating a snippet any number of times left the
    value completely unchanged (verified directly: entropy of 1 copy == entropy of 64
    copies of the same snippet), and it moved in the WRONG direction on a simulated
    collapse sweep. Computing entropy over the distribution of fingerprints instead
    means exact structural duplicates correctly collapse to one fingerprint with high
    frequency (low entropy) -- the same "distinct-count" logic as distinct_n/top_topic_
    rate, applied to AST structure instead of char n-grams or TF-IDF clusters."""
    fingerprints = []
    for code in snippets:
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        bigram_counts = Counter()
        for parent in ast.walk(tree):
            parent_type = type(parent).__name__
            for child in ast.iter_child_nodes(parent):
                bigram_counts[(parent_type, type(child).__name__)] += 1
        fingerprints.append(tuple(sorted(bigram_counts.items())))
    if not fingerprints:
        return 0.0
    total = len(fingerprints)
    entropy = 0.0
    for count in Counter(fingerprints).values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def _tfidf_matrix(snippets, ngram_range=_TFIDF_NGRAM_RANGE, max_features=4096):
    """Char n-gram TF-IDF feature matrix. Char n-grams (not word-level) reduce sensitivity
    to variable renaming while keeping the only extra dependency to scikit-learn (no
    embedding model, no GPU). Computed ONCE per batch and shared across the three metrics below --
    do not call this independently per metric, that triples the vectorization cost for
    no benefit.

    Snippets shorter than the minimum n-gram length are filtered out before vectorizing:
    such a snippet produces an all-zero TF-IDF row, and cosine_similarity of a zero
    vector against itself is 0 (not 1), which silently breaks the "diagonal == 1"
    assumption vendi_score/mean_pairwise_distance depend on and was proven (via direct
    testing) to invert their direction -- near-empty/degenerate snippets read as
    maximally diverse instead of being flagged as degenerate. This mirrors how
    ast_bigram_entropy already skips snippets that fail ast.parse."""
    min_len = ngram_range[0]
    usable = [s for s in snippets if len(s) >= min_len]
    if len(usable) < 2:
        return None
    vectorizer = TfidfVectorizer(
        analyzer='char', ngram_range=ngram_range, max_features=max_features, sublinear_tf=True,
    )
    try:
        return vectorizer.fit_transform(usable)
    except ValueError:
        return None


def mean_pairwise_distance(similarity_matrix):
    """Mean pairwise TF-IDF cosine distance from a precomputed similarity matrix.
    Crude semantic-ish proxy; shares the exact feature pipeline the future novelty
    reward's k-NN distance will use."""
    n = similarity_matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    return float(np.clip(np.mean(1.0 - similarity_matrix[iu]), 0.0, None))


def vendi_score(similarity_matrix):
    """Exponential of the Shannon entropy of the cosine-kernel eigenvalues -- the
    "effective number of distinct tasks" in the batch. Bounded in [1, N]: 1 if all
    tasks are identical, N if all are mutually orthogonal. Single global headline scalar."""
    n = similarity_matrix.shape[0]
    A = similarity_matrix / n
    eigvals = np.clip(np.linalg.eigvalsh(A), 1e-12, None)
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def top_topic_rate(tfidf_matrix, max_k=8):
    """Fraction of tasks falling into the single largest TF-IDF k-means cluster. Per the
    PROPEL paper (AZR follow-up measuring this same proposer-collapse phenomenon), this
    was their most sensitive collapse signal (32% -> 74% as collapse occurred).

    k is chosen per-batch via best silhouette score across k=2..max_k, not a fixed/guessed
    formula -- an earlier version forced n_clusters=max(2, n//4), which at small batch
    sizes forces artificial splits onto genuinely diverse data and gives a backwards
    signal (verified by a direct test: a hand-built diverse batch scored WORSE, i.e. more
    "collapsed", than a hand-built near-duplicate batch). Silhouette selection picks the k
    that actually reflects real cluster structure in that batch instead of imposing one.

    Minimum sample floor is 16, not the naive "n>=2" other metrics use: testing showed
    n=6 still gives an unreliable/backwards signal (too few points for silhouette-based k
    selection to find real structure), while n=64 (this project's actual
    data.train_batch_size) gives correct-direction results. 16 is a conservative floor
    between the confirmed-bad and confirmed-good sample sizes. Callers should read this
    alongside evaluate_diversity's 'n_evaluated' field -- a value of 1.0 here can mean
    either "collapsed" or "too few valid programs this step to tell," and those are very
    different situations on a dashboard."""
    n = tfidf_matrix.shape[0]
    if n < 16:
        return 1.0
    dense = tfidf_matrix.toarray()
    best_labels, best_score = None, -1.0
    for k in range(2, min(max_k, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(dense)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(dense, labels, metric='cosine')
        if score > best_score:
            best_labels, best_score = labels, score
    if best_labels is None:
        return 1.0
    return Counter(best_labels).most_common(1)[0][1] / n


def evaluate_diversity(snippets):
    """Full diversity suite over one batch of proposer-generated code snippets.

    Returns {} if fewer than 2 non-empty snippets (nothing meaningful to compare).
    Every metric is computed independently: if one fails, the rest still return --
    a partial result set, never an exception. Callers can safely merge the returned
    dict into a metrics dict without any try/except of their own (though the trainer's
    call site adds one anyway, belt-and-suspenders).

    Batch size is capped at _MAX_SNIPPETS (deterministic truncation, not random sampling
    -- keeps repeated calls reproducible) so this module's own worst-case cost is bounded
    independent of any caller's batch-size config.
    """
    snippets = [s for s in snippets if s]
    if len(snippets) < 2:
        return {}

    if len(snippets) > _MAX_SNIPPETS:
        logger.warning(
            "diversity batch of %d exceeds cap of %d, truncating", len(snippets), _MAX_SNIPPETS,
        )
        snippets = snippets[:_MAX_SNIPPETS]

    results = {'n_evaluated': len(snippets)}

    def _safe(name, fn, *args):
        try:
            results[name] = fn(*args)
        except Exception:
            logger.warning("diversity metric '%s' failed, skipping this step", name, exc_info=True)

    _safe('distinct_3', distinct_n, snippets, 3)
    _safe('self_bleu_3', self_bleu, snippets, 3)
    _safe('ast_bigram_entropy', ast_bigram_entropy, snippets)

    tfidf_matrix = None
    try:
        tfidf_matrix = _tfidf_matrix(snippets)
    except Exception:
        logger.warning("diversity TF-IDF matrix failed, skipping TF-IDF-based metrics", exc_info=True)

    if tfidf_matrix is not None:
        similarity_matrix = None
        try:
            similarity_matrix = cosine_similarity(tfidf_matrix)
        except Exception:
            logger.warning("diversity cosine similarity failed, skipping dependent metrics", exc_info=True)

        if similarity_matrix is not None:
            _safe('tfidf_mean_pairwise_distance', mean_pairwise_distance, similarity_matrix)
            _safe('vendi_score_tfidf', vendi_score, similarity_matrix)

        _safe('top_topic_rate', top_topic_rate, tfidf_matrix)

    return results
