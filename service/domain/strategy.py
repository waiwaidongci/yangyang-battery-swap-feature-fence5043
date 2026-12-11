"""Decision inputs, operator previews, and the service-specific policy."""
import unicodedata
from statistics import median
from .editions import identifier, identifiers, integer, switch


def text(value, label, limit=120):
    if not isinstance(value, str):
        raise ValueError(f'{label} must be text')
    clean = ' '.join(unicodedata.normalize('NFKC', value).strip().casefold().split())
    if not 1 <= len(clean) <= limit:
        raise ValueError(f'{label} must contain 1–{limit} characters')
    return clean


def integer_field(record, key, maximum, minimum=0):
    return integer(record[key], key, minimum, maximum)


def window(data):
    start = integer_field(data, 'from', 86400)
    end = integer_field(data, 'until', 86400)
    if start >= end:
        raise ValueError('until must follow from')
    return start, end


def settings(data):
    return {'holdout_bp': integer(data.get('holdout_bp', 0), 'holdout_bp', 0, 10000),
            'min_sample': integer(data.get('min_sample', 3), 'min_sample', 1, 500),
            'budget': integer(data.get('budget', 180), 'budget', 1, 3600),
            'scope_floor': integer(data.get('scope_floor', 2), 'scope_floor', 1, 30)}


def assignment_key(request):
    ctx = request['input']
    return request['scope'] + ':' + ctx.get('subject', request['receipt'])


def segment(request):
    return request['segment']


def lease(request, assignment, current):
    return None


def choice(key, score, reason, **details):
    return {'key': key, 'score': round(score, 5), 'reason': reason, **details}


def score_order(options):
    return sorted(options, key=lambda row: (-row['score'], row['key']))


def key_and_label(data):
    return {'key': identifier(data['key'], 'key'), 'label': text(data['label'], 'label')}


def preview(data):
    """Compare inputs without recording real exposures or traffic leases."""
    context_values = context(data['context'])
    options = data['entries']
    if not isinstance(options, list) or not 1 <= len(options) <= 40:
        raise ValueError('entries must contain 1–40 candidate objects')
    candidates, observation_states = {}, {}
    for item in options:
        if not isinstance(item, dict):
            raise ValueError('Each entry must be an object')
        normalized = option(item)
        key = normalized['key']
        if key in candidates:
            raise ValueError('Candidate key is duplicated')
        candidates[key] = normalized
        proposed = item.get('frame')
        if proposed is None:
            observation_states[key] = {'state': 'missing', 'values': {}}
            continue
        if not isinstance(proposed, dict) or not isinstance(proposed.get('payload'), dict):
            raise ValueError('A frame needs a schema version and payload')
        schema = integer(proposed['schema'], 'schema', 1, 99)
        try:
            values = observation(schema, proposed['payload'])
        except (KeyError, TypeError, ValueError):
            observation_states[key] = {'state': 'invalid', 'values': {}}
        else:
            observation_states[key] = {'state': 'fresh', 'values': values, 'schema': schema}
    baseline = identifier(data['baseline'], 'baseline')
    if baseline not in candidates:
        raise ValueError('baseline must identify a candidate')
    config = {'settings': settings(data), 'baseline': baseline, 'entries': candidates}
    order = select(config, context_values, observation_states, {}, integer(data.get('bucket', 0), 'bucket', 0, 9999))
    return {'results': order, 'missing': sorted(set(candidates) - {item['key'] for item in order}),
            'states': {key: frame['state'] for key, frame in observation_states.items()}}


LABELS = ('battery_collected', 'swap_cancelled')
WINDOW = 300
SHADOW = False
ACTIONS = dict(stage='stage-battery-bays', publish='activate-bay-types', bind='bind-bay-sensor',
               observe='import-bay-telemetry', decide='choose-swap-bay', feedback='record-swap-outcome')


def option(data):
    return {**key_and_label(data), 'plug': identifier(data['plug'], 'plug'),
            'nominal': integer_field(data, 'nominal', 60000, 1), 'assisted': switch(data['assisted'], 'assisted')}


def observation(schema, data):
    if schema not in (1, 2):
        raise ValueError('Unsupported bay telemetry version')
    full = integer_field(data, 'full_wh', 2000, 1)
    if schema == 1:
        percent = integer_field(data, 'percent', 100)
        return {'full': full, 'delivered': full * percent // 100, 'reserve': 15, 'total': None,
                'cells': [], 'plug': identifier(data['plug'], 'plug')}
    cells = data['cell_mv']
    if not isinstance(cells, list) or not 4 <= len(cells) <= 16:
        raise ValueError('Requires 4–16 cell voltages')
    return {'full': full, 'delivered': integer_field(data, 'available_wh', 2000),
            'reserve': integer_field(data, 'reserve_wh', 2000), 'total': integer_field(data, 'pack_mv', 70000),
            'cells': [integer(x, 'cell_mv', 1800, 4800) for x in cells], 'plug': identifier(data['plug'], 'plug')}


def context(data):
    return {'segment': identifier(data['plug'], 'plug'), 'energy': integer_field(data, 'min_wh', 2000, 1),
            'spread': integer_field(data, 'max_spread_mv', 1200, 1)}


def invariant(item, frame, query):
    if frame.get('state') == 'withdrawn':
        return ['meter_withdrawn_for_repair']
    if frame['state'] != 'fresh':
        return ['reading_not_current']
    value = frame['values']
    faults = []
    if value['cells'] and abs(sum(value['cells']) - value['total']) > 40:
        faults.append('series_voltage_residual')
    if value['reserve'] > value['delivered'] or value['delivered'] > value['full']:
        faults.append('energy_bounds')
    if value['plug'] != item['plug']:
        faults.append('connector_disagreement')
    if not value['cells'] and not item['assisted']:
        faults.append('balance_unobserved')
    if value['cells'] and max(value['cells']) - min(value['cells']) > query['spread']:
        faults.append('cell_delta_limit')
    return faults


def select(active, query, sources, history, bucket):
    output = []
    for key, row in active['entries'].items():
        frame = sources[key]
        if row['plug'] != query['segment'] or invariant(row, frame, query):
            continue
        value = frame['values']
        net = value['delivered'] - value['reserve']
        if net < query['energy'] or value['total'] and abs(value['total'] - row['nominal']) > 2000:
            continue
        spread = max(value['cells']) - min(value['cells']) if value['cells'] else None
        estimate = median(value['cells']) if value['cells'] else None
        score = min(net, 1200) / 100 + (0 if row['assisted'] else 30 - spread / 80)
        output.append(choice(key, score, 'assisted_release' if row['assisted'] else 'verified_pack',
                             usable_wh=net, cell_spread_mv=spread, median_cell_mv=estimate))
    return score_order(output)
