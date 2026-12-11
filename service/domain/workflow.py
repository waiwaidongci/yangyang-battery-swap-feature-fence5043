"""Wire the operator's actions to publication, input, and exposure transactions."""
from . import dispatch, editions, events, live_sources, recheck, strategy


def configure(db):
    editions.configure(db)
    live_sources.configure(db)
    dispatch.configure(db)
    events.configure(db)
    recheck.configure(db)


def publish(db, data):
    return editions.move(db, data, dispatch.gate if strategy.SHADOW else None)


def bind_sensor(db, data):
    """Register a sensor generation and stop recheck orders of the old meter."""
    scope = editions.identifier(data['scope'], 'scope')
    key = editions.identifier(data['key'], 'key')
    previous = live_sources.head(db, scope, key)
    result = live_sources.binding(db, data)
    if previous is not None and result['generation'] != previous['generation']:
        # 仓位先换了表：旧表尚在等读的单停在换表处，迟到旧帧凑不成结论。
        result['halted_orders'] = recheck.halt_for_new_generation(
            db, scope, key, previous['generation'], data['at'])
    else:
        result['halted_orders'] = []
    return result


def diagnose(db, data):
    args = dispatch.parse(data, strategy)
    active = editions.active(db)
    findings = []
    clear = []
    for key, record in active['entries'].items():
        observed = live_sources.view(db, args['scope'], key, args['at'], active['ttl'])
        causes = strategy.invariant(record, observed, args['input'])
        if causes:
            findings.append({'key': key, 'causes': causes, 'state': observed['state'],
                             'generation': observed['generation'], 'sequence': observed.get('sequence'),
                             'observed_at': observed.get('observed_at')})
        else:
            clear.append(key)
    return {'edition': active['edition'], 'epoch': active['epoch'], 'scope': args['scope'],
            'at': args['at'], 'findings': findings, 'clear': clear,
            'violations': sum(len(row['causes']) for row in findings)}


def source_view(db, data):
    scope = editions.identifier(data['scope'], 'scope')
    at = editions.integer(data['at'], 'at')
    active = editions.active(db)
    return {'epoch': active['epoch'], 'edition': active['edition'], 'scope': scope,
            'sources': {key: live_sources.view(db, scope, key, at, active['ttl']) for key in active['entries']}}


ACTIONS = {
    strategy.ACTIONS['stage']: lambda db, data: editions.stage(db, data, strategy),
    strategy.ACTIONS['publish']: publish,
    strategy.ACTIONS['bind']: bind_sensor,
    strategy.ACTIONS['observe']: lambda db, data: live_sources.ingest(db, data, strategy),
    strategy.ACTIONS['decide']: lambda db, data: dispatch.run(db, data, strategy),
    strategy.ACTIONS['feedback']: lambda db, data: events.attribute(db, data, strategy),
    'diagnose-current-inputs': diagnose,
    'active-edition': lambda db, data: editions.active(db),
    'edition-history': editions.history,
    'edition-changes': editions.changes,
    'activation-at': editions.by_time,
    'edition-quarantine': editions.quarantine,
    'restore-edition': lambda db, data: editions.move(db, data, restore=True),
    'inspect-source': live_sources.report,
    'inspect-frame': live_sources.frame,
    'source-readiness': lambda db, data: live_sources.readiness(db, data, editions.active(db)),
    'observe-scope': source_view,
    'decision-preview': lambda db, data: strategy.preview(data),
    'read-decision-receipt': dispatch.review,
    'compare-receipt-inputs': dispatch.changes_since_receipt,
    'read-feedback-timeline': events.timeline,
    'read-feedback-summary': lambda db, data: events.summary(db, data, strategy),
    'unresolved-feedback': lambda db, data: events.unresolved(db, data, strategy),
    'sample-outcomes': lambda db, data: events.sample(db, data, strategy),
    # 监测表复检单（从仓位诊断入口开单，按标定卡灯色规则收工/送修/再测）。
    'register-calibration-card': recheck.register_card,
    'read-calibration-card': recheck.read_card,
    'open-recheck-order': recheck.open_order,
    'import-recheck-reading': lambda db, data: recheck.ingest_reading(db, data, strategy),
    'read-recheck-order': recheck.read_order,
    'list-recheck-orders': recheck.list_orders,
    'sign-repair-order': recheck.sign_off_repair,
    'recheck-shift-estimate': recheck.shift_estimate,
}
if strategy.SHADOW:
    ACTIONS['mirror-search-query'] = lambda db, data: dispatch.mirror(db, data, strategy)

REPLAY_ACTIONS = {strategy.ACTIONS[action] for action in ('stage', 'publish', 'bind', 'observe', 'feedback')}
# 这些写入动作按 Idempotency-Key 安全重放；签收自身也有唯一约束双保险，重试不重复派修。
REPLAY_ACTIONS.update({
    'register-calibration-card', 'open-recheck-order', 'import-recheck-reading', 'sign-repair-order',
})
