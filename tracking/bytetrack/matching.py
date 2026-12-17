import numpy as np
import scipy.sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from . import kalman_filter


def merge_matches(m1, m2, shape):
    """Compose two matchings O-P and P-Q into one O-Q matching.

    Args:
        m1: (o, p) index pairs.
        m2: (p, q) index pairs.
        shape: (O, P, Q) sizes.

    Returns:
        (matches, unmatched_O, unmatched_Q).
    """
    O, P, Q = shape
    m1 = np.asarray(m1)
    m2 = np.asarray(m2)

    M1 = scipy.sparse.coo_matrix((np.ones(len(m1)), (m1[:, 0], m1[:, 1])), shape=(O, P))
    M2 = scipy.sparse.coo_matrix((np.ones(len(m2)), (m2[:, 0], m2[:, 1])), shape=(P, Q))

    mask = M1 * M2
    match = mask.nonzero()
    match = list(zip(match[0], match[1]))
    unmatched_O = tuple(set(range(O)) - {i for i, j in match})
    unmatched_Q = tuple(set(range(Q)) - {j for i, j in match})

    return match, unmatched_O, unmatched_Q


def _indices_to_matches(cost_matrix, indices, thresh):
    matched_cost = cost_matrix[tuple(zip(*indices))]
    matched_mask = matched_cost <= thresh

    matches = indices[matched_mask]
    unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
    unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))

    return matches, unmatched_a, unmatched_b


def linear_assignment(cost_matrix, thresh):
    """Match rows to columns at minimum total cost, leaving costly pairs unmatched.

    Same contract as lap.lapjv(extend_cost=True, cost_limit=thresh): every unmatched
    row or column costs thresh / 2, so a pair is matched only when its cost is below
    thresh. Infinite costs are never matched. Solved by scipy on the extended matrix.

    Args:
        cost_matrix: n x m float costs.
        thresh: finite cost limit.

    Returns:
        (matches, unmatched_rows, unmatched_cols): matches is a k x 2 int array of
        (row, col); the others are the row and column indices left out.
    """
    n_rows, n_cols = cost_matrix.shape
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(n_rows)), tuple(range(n_cols))
    size = n_rows + n_cols
    extended = np.full((size, size), thresh / 2.0)
    extended[n_rows:, n_cols:] = 0.0
    extended[:n_rows, :n_cols] = cost_matrix
    rows, cols = linear_sum_assignment(extended)
    real = (rows < n_rows) & (cols < n_cols)
    matches = np.column_stack([rows[real], cols[real]]).astype(int)
    unmatched_a = np.setdiff1d(np.arange(n_rows), matches[:, 0])
    unmatched_b = np.setdiff1d(np.arange(n_cols), matches[:, 1])
    return matches, unmatched_a, unmatched_b


def ious(atlbrs, btlbrs):
    """Pairwise IoU of two box sets, with the +1 pixel convention of cython_bbox.

    Args:
        atlbrs: n boxes as (x1, y1, x2, y2), list or array.
        btlbrs: m boxes as (x1, y1, x2, y2), list or array.

    Returns:
        n x m float array of IoU; 0 for disjoint boxes.
    """
    a = np.asarray(atlbrs, dtype=float).reshape(-1, 4)
    b = np.asarray(btlbrs, dtype=float).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=float)

    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    inter_w = (
        np.minimum(a[:, None, 2], b[None, :, 2])
        - np.maximum(a[:, None, 0], b[None, :, 0])
        + 1
    )
    inter_h = (
        np.minimum(a[:, None, 3], b[None, :, 3])
        - np.maximum(a[:, None, 1], b[None, :, 1])
        + 1
    )
    inter = np.clip(inter_w, 0, None) * np.clip(inter_h, 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def iou_distance(atracks, btracks):
    """Cost matrix 1 - IoU between two track lists or box arrays.

    Args:
        atracks: STrack list or tlbr arrays.
        btracks: STrack list or tlbr arrays.

    Returns:
        n x m cost matrix.
    """
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (
        len(btracks) > 0 and isinstance(btracks[0], np.ndarray)
    ):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlbr for track in atracks]
        btlbrs = [track.tlbr for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix


def v_iou_distance(atracks, btracks):
    """Cost matrix 1 - IoU between the predicted boxes of two track lists.

    Args:
        atracks: STrack list or tlbr arrays.
        btracks: STrack list or tlbr arrays.

    Returns:
        n x m cost matrix.
    """
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (
        len(btracks) > 0 and isinstance(btracks[0], np.ndarray)
    ):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in atracks]
        btlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious

    return cost_matrix


def embedding_distance(tracks, detections, metric="cosine"):
    """Appearance distance between track and detection features.

    Args:
        tracks: STrack list with smooth_feat.
        detections: list with curr_feat.
        metric: scipy cdist metric.

    Returns:
        n x m cost matrix.
    """
    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=float)
    if cost_matrix.size == 0:
        return cost_matrix
    det_features = np.asarray([track.curr_feat for track in detections], dtype=float)
    track_features = np.asarray([track.smooth_feat for track in tracks], dtype=float)
    cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))
    return cost_matrix


def gate_cost_matrix(kf, cost_matrix, tracks, detections, only_position=False):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    measurements = np.asarray([det.to_xyah() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position
        )
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
    return cost_matrix


def fuse_motion(kf, cost_matrix, tracks, detections, only_position=False, lambda_=0.98):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = kalman_filter.chi2inv95[gating_dim]
    measurements = np.asarray([det.to_xyah() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position, metric="maha"
        )
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
        cost_matrix[row] = lambda_ * cost_matrix[row] + (1 - lambda_) * gating_distance
    return cost_matrix


def fuse_iou(cost_matrix, tracks, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    reid_sim = 1 - cost_matrix
    iou_dist = iou_distance(tracks, detections)
    iou_sim = 1 - iou_dist
    fuse_sim = reid_sim * (1 + iou_sim) / 2
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_cost = 1 - fuse_sim
    return fuse_cost


def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    fuse_cost = 1 - fuse_sim
    return fuse_cost
