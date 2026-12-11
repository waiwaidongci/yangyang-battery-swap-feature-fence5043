"""Monitoring-meter recheck orders issued from slot diagnosis.

A recheck order watches one bound meter generation and only accepts frames
uploaded after the order was opened.  Frames use the new-style telemetry
(schema 2); the lamp colour is the same red/green colour slot diagnosis uses,
where red means a series-voltage residual.  Every frame is answered with the
calibration-card rule: finish (收工), repair (送修) or continue (再测).

The module also owns:

* calibration cards and the exact error/occupancy promises written per order;
* repair sign-off with retry-safe idempotency (no duplicate dispatch);
* the recommendation suspension that follows a repair verdict, including after
  a later frame turns green;
* halting open orders when the slot replaces the meter (old, late frames can
  no longer conclude anything and never enter the shift estimate);
* the unbiased shift estimate of the batch's true bad-meter proportion.
"""
import hashlib
import json
import sqlite3

from fractions import Fraction

from ..codec import encode
from ..errors import ServiceError
from . import calibration, live_sources
from .editions import identifier, integer

ORDER_OPEN = 'open'
ORDER_FINISHED = 'finished'          # 收工定案
ORDER_REPAIR = 'repair'              # 送修定案（待修理班签收）
ORDER_HALTED = 'halted'              # 仓位换表，旧表单停在换表处
CLOSED_STATES = (ORDER_FINISHED, ORDER_REPAIR)   # 只有定案单进交班估数，停单单除外

ADVICE_TEXT = {
    calibration.FINISH: '收工',
    calibration.REPAIR: '送修',
    calibration.CONTINUE: '再测',
}


def configure(db):
    db.execute('''CREATE TABLE IF NOT EXISTS calibration_card(
        card TEXT PRIMARY KEY,
        good_red_pct INTEGER NOT NULL,
        bad_red_pct INTEGER NOT NULL,
        false_repair_cap_bp INTEGER NOT NULL,
        false_close_cap_bp INTEGER NOT NULL,
        max_reads INTEGER NOT NULL,
        policy TEXT NOT NULL,
        promises TEXT NOT NULL,
        registered_at INTEGER NOT NULL
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS recheck_order(
        order_id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        meter TEXT NOT NULL,
        generation INTEGER NOT NULL,
        card TEXT NOT NULL REFERENCES calibration_card(card),
        status TEXT NOT NULL,
        reads INTEGER NOT NULL DEFAULT 0,
        reds INTEGER NOT NULL DEFAULT 0,
        opened_at INTEGER NOT NULL,
        closed_at INTEGER,
        disposition TEXT,
        halted_at INTEGER,
        halt_reason TEXT,
        policy_snapshot TEXT NOT NULL,
        promise_snapshot TEXT NOT NULL
    )''')
    db.execute('''CREATE UNIQUE INDEX IF NOT EXISTS one_open_order_per_meter
        ON recheck_order(scope,meter,generation) WHERE status='open' ''')
    db.execute('''CREATE TABLE IF NOT EXISTS recheck_frame(
        order_id TEXT NOT NULL REFERENCES recheck_order(order_id),
        frame_seq INTEGER NOT NULL,
        at INTEGER NOT NULL,
        color TEXT NOT NULL,
        residual_mv INTEGER NOT NULL,
        body TEXT NOT NULL,
        digest TEXT NOT NULL,
        PRIMARY KEY(order_id,frame_seq)
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS repair_signoff(
        order_id TEXT PRIMARY KEY REFERENCES recheck_order(order_id),
        signed_at INTEGER NOT NULL,
        crew TEXT NOT NULL
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS meter_suspension(
        scope TEXT NOT NULL,
        meter TEXT NOT NULL,
        generation INTEGER NOT NULL,
        order_id TEXT NOT NULL,
        suspended_at INTEGER NOT NULL,
        PRIMARY KEY(scope,meter,generation)
    )''')


def _load_card_row(db, card):
    row = db.execute('SELECT * FROM calibration_card WHERE card=?', (card,)).fetchone()
    if row is None:
        raise ServiceError(404, 'unknown_card', 'Register the calibration card before opening orders')
    return row


def _card_view(row):
    return {
        'card': row['card'],
        'good_red_pct': row['good_red_pct'],
        'bad_red_pct': row['bad_red_pct'],
        'false_repair_cap_bp': row['false_repair_cap_bp'],
        'false_close_cap_bp': row['false_close_cap_bp'],
        'max_reads': row['max_reads'],
        'policy': json.loads(row['policy']),
        'promises': json.loads(row['promises']),
    }


def register_card(db, data):
    card = identifier(data['card'], 'card')
    payload = {key: data[key] for key in ('good_red_pct', 'bad_red_pct',
                                          'false_repair_cap_bp', 'false_close_cap_bp', 'max_reads')}
    at = integer(data['at'], 'at')
    try:
        built = calibration.build_card(**payload)
    except calibration.CardInfeasible as exc:
        # 两边限额实在守不住才退卡。
        raise ServiceError(422, 'card_infeasible', str(exc)) from exc
    existing = db.execute('SELECT * FROM calibration_card WHERE card=?', (card,)).fetchone()
    if existing is not None:
        stored = {key: existing[key] for key in payload}
        if stored != payload:
            raise ServiceError(409, 'card_changed',
                               'A card id is immutable; register revised parameters under a new card')
        return {**_card_view(existing), 'reused': True}
    db.execute('''INSERT INTO calibration_card(card,good_red_pct,bad_red_pct,false_repair_cap_bp,
        false_close_cap_bp,max_reads,policy,promises,registered_at)
        VALUES(?,?,?,?,?,?,?,?,?)''',
               (card, payload['good_red_pct'], payload['bad_red_pct'],
                payload['false_repair_cap_bp'], payload['false_close_cap_bp'], payload['max_reads'],
                encode(built['policy']), encode(built['promises']), at))
    row = db.execute('SELECT * FROM calibration_card WHERE card=?', (card,)).fetchone()
    return {**_card_view(row), 'reused': False}


def read_card(db, data):
    return _card_view(_load_card_row(db, identifier(data['card'], 'card')))


def open_order(db, data):
    order_id = identifier(data['order'], 'order')
    scope = identifier(data['scope'], 'scope')
    meter = identifier(data['meter'], 'meter')
    at = integer(data['at'], 'at')
    card_row = _load_card_row(db, identifier(data['card'], 'card'))
    binding = live_sources.head(db, scope, meter)
    if binding is None or not binding['enabled']:
        raise ServiceError(409, 'meter_not_bound', 'The meter needs an enabled slot binding before recheck')
    if at < binding['as_of']:
        raise ServiceError(409, 'order_before_binding', 'The order cannot predate the current meter binding')
    duplicate = db.execute('SELECT * FROM recheck_order WHERE order_id=?', (order_id,)).fetchone()
    if duplicate is not None:
        raise ServiceError(409, 'order_id_taken', 'Use a new order identifier')
    policy = json.loads(card_row['policy'])
    promises = json.loads(card_row['promises'])
    try:
        db.execute('''INSERT INTO recheck_order(order_id,scope,meter,generation,card,status,opened_at,
            policy_snapshot,promise_snapshot) VALUES(?,?,?,?,?,?,?,?,?)''',
                   (order_id, scope, meter, binding['generation'], card_row['card'], ORDER_OPEN, at,
                    encode(policy), encode(promises)))
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, 'open_order_exists',
                           'This meter generation already has an open recheck order') from exc
    return {'order': order_id, 'scope': scope, 'meter': meter, 'generation': binding['generation'],
            'card': card_row['card'], 'status': ORDER_OPEN, 'opened_at': at,
            'max_reads': card_row['max_reads'], 'reads': 0, 'advice': None,
            'lamp_sequence': [], 'promises': promises}


def _order_view(db, row):
    frames = [{'frame_seq': item['frame_seq'], 'at': item['at'], 'color': item['color'],
               'residual_mv': item['residual_mv']}
              for item in db.execute('''SELECT frame_seq,at,color,residual_mv FROM recheck_frame
                WHERE order_id=? ORDER BY frame_seq''', (row['order_id'],))]
    signoff = db.execute('SELECT * FROM repair_signoff WHERE order_id=?',
                         (row['order_id'],)).fetchone()
    view = {
        'order': row['order_id'], 'scope': row['scope'], 'meter': row['meter'],
        'generation': row['generation'], 'card': row['card'], 'status': row['status'],
        'opened_at': row['opened_at'], 'reads': row['reads'], 'reds': row['reds'],
        'lamp_sequence': [frame['color'] for frame in frames],
        'frames': frames,
        'advice': row['disposition'] if row['status'] in CLOSED_STATES else None,
        'disposition': row['disposition'],
        'closed_at': row['closed_at'],
        'halted_at': row['halted_at'], 'halt_reason': row['halt_reason'],
        'promises': json.loads(row['promise_snapshot']),
        'signed_off': dict(signoff) if signoff else None,
    }
    return view


def read_order(db, data):
    order_id = identifier(data['order'], 'order')
    row = db.execute('SELECT * FROM recheck_order WHERE order_id=?', (order_id,)).fetchone()
    if row is None:
        raise ServiceError(404, 'unknown_order', 'The recheck order does not exist')
    return _order_view(db, row)


def ingest_reading(db, data, policy):
    """Accept one post-opening telemetry frame and answer with card advice."""
    order_id = identifier(data['order'], 'order')
    row = db.execute('SELECT * FROM recheck_order WHERE order_id=?', (order_id,)).fetchone()
    if row is None:
        raise ServiceError(404, 'unknown_order', 'The recheck order does not exist')
    if row['status'] != ORDER_OPEN:
        raise ServiceError(409, 'order_closed', 'Only open orders accept new frames')
    at = integer(data['at'], 'at')
    frame_seq = integer(data['frame_seq'], 'frame_seq', 1)
    schema = integer(data['schema'], 'schema', 1, 99)
    payload = data['payload']
    if not isinstance(payload, dict):
        raise ValueError('payload must be an object')
    prior = db.execute('SELECT at,frame_seq,digest FROM recheck_frame WHERE order_id=? '
                       'ORDER BY frame_seq DESC LIMIT 1', (order_id,)).fetchone()
    if prior and (frame_seq <= prior['frame_seq'] or at < prior['at']):
        raise ServiceError(409, 'frame_out_of_order', 'Recheck frames must advance in sequence and time')
    # 只看开单后送来的新帧。
    if at <= row['opened_at']:
        raise ServiceError(409, 'frame_before_order', 'Only frames uploaded after the order opened count')
    if schema != 2:
        raise ServiceError(422, 'legacy_frame_unsupported', 'Recheck requires new-style schema 2 telemetry')
    values = policy.observation(schema, payload)       # 插头/电量/单体等台架核验
    color = calibration.lamp_color(values)             # 沿用仓位诊断灯色
    residual = abs(sum(values['cells']) - values['total'])
    digest = json.dumps({'at': at, 'schema': schema, 'payload': payload},
                        ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    known = db.execute('SELECT frame_seq FROM recheck_frame WHERE order_id=? AND frame_seq=?',
                       (order_id, frame_seq)).fetchone()
    if known is not None:
        raise ServiceError(409, 'frame_seq_taken', 'A frame sequence cannot be reused on an order')

    reads = row['reads'] + 1
    reds = row['reds'] + (1 if color == calibration.LAMP_RED else 0)
    card_row = _load_card_row(db, row['card'])
    max_reads = card_row['max_reads']
    if reads > max_reads:
        raise ServiceError(409, 'reading_budget_spent', 'The card reading budget is exhausted')
    rule = json.loads(row['policy_snapshot'])
    choice = calibration.advise(rule, reads, reds)

    db.execute('''INSERT INTO recheck_frame(order_id,frame_seq,at,color,residual_mv,body,digest)
        VALUES(?,?,?,?,?,?,?)''',
               (order_id, frame_seq, at, color, residual, encode(values),
                hashlib.sha256(digest.encode()).hexdigest()))
    # 卡规则在最深层必为终态，因此最后一次读数一定定案；否则属于卡片构造缺陷。
    if reads == max_reads and choice not in calibration.TERMINAL:
        raise ServiceError(500, 'policy_incomplete', 'The card rule fails to conclude at the last reading')
    closing = choice in calibration.TERMINAL
    status = row['status']
    disposition = None
    closed_at = None
    if closing:
        disposition = choice
        status = ORDER_REPAIR if disposition == calibration.REPAIR else ORDER_FINISHED
        closed_at = at
        if disposition == calibration.REPAIR:
            # 一旦送修即暂停该代表荐仓，之后转绿也不恢复。
            db.execute('''INSERT OR IGNORE INTO meter_suspension(scope,meter,generation,order_id,suspended_at)
                VALUES(?,?,?,?,?)''', (row['scope'], row['meter'], row['generation'], order_id, at))
    db.execute('''UPDATE recheck_order SET reads=?,reds=?,status=?,disposition=?,closed_at=?
        WHERE order_id=?''', (reads, reds, status, disposition, closed_at, order_id))
    updated = db.execute('SELECT * FROM recheck_order WHERE order_id=?', (order_id,)).fetchone()
    return {'order': order_id, 'frame_seq': frame_seq, 'at': at, 'lamp': color,
            'residual_mv': residual, 'reads': reads, 'reds': reds,
            'advice': choice, 'advice_text': ADVICE_TEXT[choice],
            'status': updated['status'], 'disposition': disposition,
            'lamp_sequence': [item['color'] for item in db.execute(
                'SELECT color FROM recheck_frame WHERE order_id=? ORDER BY frame_seq', (order_id,))]}


def sign_off_repair(db, data):
    """Repair crew signs for one order; retries never dispatch a second repair."""
    order_id = identifier(data['order'], 'order')
    crew = identifier(data['crew'], 'crew')
    at = integer(data['at'], 'at')
    row = db.execute('SELECT * FROM recheck_order WHERE order_id=?', (order_id,)).fetchone()
    if row is None:
        raise ServiceError(404, 'unknown_order', 'The recheck order does not exist')
    if row['status'] != ORDER_REPAIR:
        raise ServiceError(409, 'not_a_repair_order', 'Only repair verdicts can be signed off')
    existing = db.execute('SELECT * FROM repair_signoff WHERE order_id=?', (order_id,)).fetchone()
    if existing is not None:
        return {'order': order_id, 'signed_at': existing['signed_at'], 'crew': existing['crew'],
                'reused': True, 'duplicate_dispatch': False}
    db.execute('INSERT INTO repair_signoff VALUES(?,?,?)', (order_id, at, crew))
    return {'order': order_id, 'signed_at': at, 'crew': crew, 'reused': False,
            'duplicate_dispatch': False}


def halt_for_new_generation(db, scope, meter, old_generation, at):
    """Stop every still-open order of a meter generation when the slot swaps it."""
    halted = []
    rows = db.execute('''SELECT * FROM recheck_order WHERE scope=? AND meter=? AND generation=?
        AND status=?''', (scope, meter, old_generation, ORDER_OPEN)).fetchall()
    for row in rows:
        db.execute('''UPDATE recheck_order SET status=?,halted_at=?,halt_reason=?
            WHERE order_id=?''', (ORDER_HALTED, at, 'meter_replaced', row['order_id']))
        halted.append(row['order_id'])
    return halted


def suspended_pairs(db, scope):
    rows = db.execute('''SELECT meter,generation,order_id,suspended_at FROM meter_suspension
        WHERE scope=? ORDER BY meter,generation''', (scope,)).fetchall()
    return [dict(row) for row in rows]


def list_orders(db, data):
    scope = identifier(data['scope'], 'scope')
    limit = integer(data.get('limit', 50), 'limit', 1, 100)
    rows = db.execute('SELECT order_id FROM recheck_order WHERE scope=? ORDER BY opened_at,order_id LIMIT ?',
                      (scope, limit)).fetchall()
    return {'scope': scope, 'orders': [
        _order_view(db, db.execute('SELECT * FROM recheck_order WHERE order_id=?',
                                   (row['order_id'],)).fetchone()) for row in rows]}


def shift_estimate(db, data):
    """Estimate the true bad-meter proportion from one card's finalized orders."""
    scope = identifier(data['scope'], 'scope')
    card = identifier(data['card'], 'card')
    card_row = _load_card_row(db, card)
    promises = json.loads(card_row['promises'])
    alpha = Fraction(promises['false_repair']['numerator'],
                     promises['false_repair']['denominator'])
    beta = Fraction(promises['false_close']['numerator'],
                    promises['false_close']['denominator'])
    rows = db.execute('''SELECT status,count(*) AS n FROM recheck_order
        WHERE scope=? AND card=? AND status IN (?,?) GROUP BY status''',
                      (scope, card, ORDER_FINISHED, ORDER_REPAIR)).fetchall()
    counts = {row['status']: row['n'] for row in rows}
    finish_count = counts.get(ORDER_FINISHED, 0)
    repair_count = counts.get(ORDER_REPAIR, 0)
    finalized = finish_count + repair_count
    halted = db.execute("SELECT count(*) AS n FROM recheck_order WHERE scope=? AND card=? AND status=?",
                        (scope, card, ORDER_HALTED)).fetchone()['n']
    estimate = calibration.prevalence_estimate(alpha, beta, repair_count, finish_count)
    result = {
        'scope': scope, 'card': card, 'finalized': finalized,
        'repair_count': repair_count, 'finish_count': finish_count,
        'excluded_halted': halted,
        'false_repair_probability': promises['false_repair'],
        'false_close_probability': promises['false_close'],
        'estimate': None,
    }
    if estimate is not None:
        result['estimate'] = calibration.fraction_value(estimate)
    return result
