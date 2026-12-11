"""Calibration-card decision policy for monitoring-meter recheck orders.

The bench card states how often a good (accurate) meter and a bad (drifting)
meter light red.  Each frame is either red or green, readings of one meter are
independent, and a card allows at most a small fixed number of readings.

The service picks a deterministic sequential rule: after every frame the order
tells the worker to finish (keep the meter), repair it, or take another
reading; by the last allowed reading the rule must conclude.  Two error
probabilities are bounded by the card:

* ``alpha`` = P(repair | good meter), the false-repair chance (好表误修);
* ``beta``  = P(finish | bad meter), the false-close / miss chance (坏表漏修).

All arithmetic uses :class:`fractions.Fraction` so the numbers written on the
order when it opens are exactly the numbers the executed rule achieves.  The
module has no SQLite dependency and is deterministic across processes: the same
card plus the same colour sequence always yields the same disposition.
"""
from dataclasses import dataclass
from fractions import Fraction

FINISH = 'finish'        # 收工：监测表合格，继续上岗
REPAIR = 'repair'        # 送修：监测表失准
CONTINUE = 'continue'    # 再测：本帧还不能定案

LAMP_RED = 'red'         # 报串压异常的帧亮红
LAMP_GREEN = 'green'     # 检查正常的帧亮绿
TERMINAL = (FINISH, REPAIR)

# 仓位诊断沿用的串压残差门槛，与 strategy.invariant 保持一致（40 mV）。
SERIES_RESIDUAL_MV = 40

MIN_RED_PCT = 5
MAX_RED_PCT = 95
MAX_ERROR_CAP_BP = 4999          # 两项误判上限都必须严格低于一半
MIN_READS = 1
MAX_READS_LIMIT = 4

DEFAULT_CARD = {
    'card': 'bench-default',
    'good_red_pct': 25,          # 完好表每次亮红的机会 1/4
    'bad_red_pct': 75,           # 失准表每次亮红的机会 3/4
    'false_repair_cap_bp': 1700,  # 好表误送修至多 17%
    'false_close_cap_bp': 3100,   # 坏表错收工至多 31%
    'max_reads': 3,               # 每张单连读三次，第三次定案
}


class CardInfeasible(ValueError):
    """No decision tree of the allowed depth can hold both error caps."""


@dataclass(frozen=True)
class PolicyPoint:
    alpha: Fraction               # P(repair | good)
    beta: Fraction                # P(finish | bad)
    good_reads: Fraction          # 好表在该子树内还要读几次
    choice: str
    children: tuple = ()


def dominates(left, right):
    """True when *left* is no worse on every axis and strictly better once."""
    if left is right:
        return False
    no_worse = (left.alpha <= right.alpha and left.beta <= right.beta
                and left.good_reads <= right.good_reads)
    strictly_better = (left.alpha, left.beta, left.good_reads) != (
        right.alpha, right.beta, right.good_reads)
    return no_worse and strictly_better


def _prune(points):
    unique = []
    seen = set()
    for point in points:
        key = (point.alpha, point.beta, point.good_reads, point.choice, point.children)
        if key not in seen:
            seen.add(key)
            unique.append(point)
    kept = [point for point in unique
            if not any(dominates(other, point) for other in unique)]
    return sorted(kept, key=lambda point: (point.good_reads, point.beta,
                                           point.alpha, point.choice))


def _frontier(p_good_red, p_bad_red, depth, reds, limit, memo):
    """Pareto frontier of every rule available at state (depth, reds)."""
    key = (depth, reds)
    if key in memo:
        return memo[key]
    points = [
        PolicyPoint(Fraction(0), Fraction(1), Fraction(0), FINISH),
        PolicyPoint(Fraction(1), Fraction(0), Fraction(0), REPAIR),
    ]
    if depth < limit:
        red_child = _frontier(p_good_red, p_bad_red, depth + 1, reds + 1, limit, memo)
        green_child = _frontier(p_good_red, p_bad_red, depth + 1, reds, limit, memo)
        for red_point in red_child:
            for green_point in green_child:
                alpha = (p_good_red * red_point.alpha
                         + (1 - p_good_red) * green_point.alpha)
                beta = (p_bad_red * red_point.beta
                        + (1 - p_bad_red) * green_point.beta)
                good_reads = (1 + p_good_red * red_point.good_reads
                              + (1 - p_good_red) * green_point.good_reads)
                points.append(PolicyPoint(alpha, beta, good_reads, CONTINUE,
                                          (red_point, green_point)))
    result = _prune(points)
    memo[key] = result
    return result


def _walk(point, depth, reds, policy):
    policy[f'{depth}:{reds}'] = point.choice
    if point.choice == CONTINUE:
        red_point, green_point = point.children
        _walk(red_point, depth + 1, reds + 1, policy)
        _walk(green_point, depth + 1, reds, policy)


def expected_reads(point, p_red):
    """Expected number of further readings under a red probability *p_red*."""
    if point.choice != CONTINUE:
        return Fraction(0)
    red_point, green_point = point.children
    return (1 + p_red * expected_reads(red_point, p_red)
            + (1 - p_red) * expected_reads(green_point, p_red))


def build_card(good_red_pct, bad_red_pct, false_repair_cap_bp,
               false_close_cap_bp, max_reads):
    """Validate a card and return the Pareto-efficient rule it promises.

    Selection among all cap-respecting rules is lexicographic: minimise the
    good meter's bench occupancy first (标定台诉求), then the bad-meter miss
    rate (修理班诉求), then the false-repair rate.  Consequently no surviving
    rule can let a good meter read less without missing more bad meters, or
    miss fewer bad meters without occupying a good meter longer.
    """
    if not (MIN_READS <= max_reads <= MAX_READS_LIMIT):
        raise ValueError(f'max_reads must be between {MIN_READS} and {MAX_READS_LIMIT}')
    for label, value in (('good_red_pct', good_red_pct), ('bad_red_pct', bad_red_pct)):
        if type(value) is not int or not MIN_RED_PCT <= value <= MAX_RED_PCT:
            raise ValueError(f'{label} must be an integer percentage in {MIN_RED_PCT}..{MAX_RED_PCT}')
    if bad_red_pct <= good_red_pct:
        raise ValueError('bad_red_pct must exceed good_red_pct')
    for label, value in (('false_repair_cap_bp', false_repair_cap_bp),
                         ('false_close_cap_bp', false_close_cap_bp)):
        if type(value) is not int or not 1 <= value <= MAX_ERROR_CAP_BP:
            raise ValueError(f'{label} must be an integer in 1..{MAX_ERROR_CAP_BP} basis points')

    p_good = Fraction(good_red_pct, 100)
    p_bad = Fraction(bad_red_pct, 100)
    cap_alpha = Fraction(false_repair_cap_bp, 10_000)
    cap_beta = Fraction(false_close_cap_bp, 10_000)
    frontier = _frontier(p_good, p_bad, 0, 0, max_reads, {})
    feasible = [point for point in frontier
                if point.alpha <= cap_alpha and point.beta <= cap_beta]
    if not feasible:
        best_alpha = min(point.alpha for point in frontier)
        best_beta = min(point.beta for point in frontier)
        raise CardInfeasible(
            'No rule within %d readings holds both caps; best available alpha=%s, beta=%s'
            % (max_reads, best_alpha, best_beta))
    chosen = min(feasible, key=lambda point: (point.good_reads, point.beta,
                                              point.alpha, point.choice))
    policy = {}
    _walk(chosen, 0, 0, policy)
    return {
        'params': {
            'good_red_pct': good_red_pct,
            'bad_red_pct': bad_red_pct,
            'false_repair_cap_bp': false_repair_cap_bp,
            'false_close_cap_bp': false_close_cap_bp,
            'max_reads': max_reads,
        },
        'policy': policy,
        'promises': {
            'false_repair': fraction_value(chosen.alpha),
            'false_close': fraction_value(chosen.beta),
            'good_mean_reads': fraction_value(chosen.good_reads),
            'bad_mean_reads': fraction_value(expected_reads(chosen, p_bad)),
        },
        'root': chosen,
    }


def advise(policy, reads, reds):
    """Disposition hint after *reads* frames with *reds* red lamps."""
    try:
        return policy[f'{reads}:{reds}']
    except KeyError as exc:
        raise ValueError(f'No policy entry for state reads={reads}, reds={reds}') from exc


def lamp_color(values):
    """Lamp colour used by slot diagnosis: red on series-voltage residual."""
    residual = abs(sum(values['cells']) - values['total'])
    return LAMP_RED if residual > SERIES_RESIDUAL_MV else LAMP_GREEN


def fraction_value(value):
    """Exact fraction plus bounded decimal views for JSON responses."""
    return {
        'numerator': value.numerator,
        'denominator': value.denominator,
        'value': round(value.numerator / value.denominator, 8),
        'percent': round(100 * value.numerator / value.denominator, 4),
    }


def prevalence_estimate(alpha, beta, repair_count, finish_count):
    """Unbiased plug-in estimate of the batch's true bad-meter proportion.

    With ``r`` the observed repair fraction, ``alpha = P(repair|good)`` and
    ``beta = P(finish|bad)``::

        r = (1 - pi) * alpha + pi * (1 - beta)
        pi_hat = (r - alpha) / (1 - alpha - beta)

    The estimator is exactly unbiased for every true proportion ``pi``.  Its
    value is intentionally not clamped: negative or above-one shift estimates
    are reported as they are.
    """
    finalized = repair_count + finish_count
    if finalized == 0:
        return None
    repair_fraction = Fraction(repair_count, finalized)
    return (repair_fraction - alpha) / (1 - alpha - beta)
