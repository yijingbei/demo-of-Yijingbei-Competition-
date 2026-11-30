"""Bounded joint altitude selection preserving public/LLM coverage intent.

No uncalibrated assumption that a lower aircraft is intrinsically safer. The
LLM may choose a 3D waypoint; otherwise the published initial level is retained.
"""
import math

from .state import live_units, platform_air


def optimize_flight_levels(brief, obs, goals=None):
    aircraft = [u for u in live_units(brief, obs) if platform_air(brief, u['entity_id'])]
    declared = brief.get('defence', {}).get('aircraft_flight_levels_m', {})
    initial = {a['entity_id']: a['initial_position_m'][2] for a in brief.get('own_assets', [])}
    ground = max([0., *[r['elevation_m'] for r in brief.get('visibility_contract', {}).get('terrain_regions', [])]])
    floor, ceiling, separation = ground+20., 3000., 20.
    if len(aircraft) > 8 or floor+separation*max(0, len(aircraft)-1) > ceiling:
        raise ValueError('flight level model has no declared feasible height envelope')
    reference = {}
    for unit in aircraft:
        uid = unit['entity_id']
        goal = (goals or {}).get(uid)
        position = goal.position_m if goal else None
        explicit = position and len(position) == 3 and goal.goal_type in {'waypoint', 'disengage'}
        level = position[2] if explicit else declared.get(uid, initial.get(uid, unit['position_m'][2]))
        reference[uid] = max(floor, min(ceiling, level))
    aircraft.sort(key=lambda u: (reference[u['entity_id']], u['entity_id']))
    grid = sorted({max(floor, min(ceiling, h+separation*i))
                   for h in [floor, *reference.values()] for i in range(-len(aircraft), len(aircraft)+1)})
    previous = {None: (0., ())}
    for unit in aircraft:
        uid = unit['entity_id']
        current = {}
        for height in grid:
            loss = ((height-reference[uid])/100.)**2 + .001*((height-unit['position_m'][2])/100.)**2
            candidates = [(cost+loss, levels+(height,)) for prior, (cost, levels) in previous.items()
                          if prior is None or height-prior >= separation-1e-9]
            if candidates:
                current[height] = min(candidates)
        previous = current
    if not previous:
        raise ValueError('flight level discretization is infeasible')
    value, levels = min(previous.values())
    commands = {u['entity_id']: z for u, z in zip(aircraft, levels)}
    if (any(not math.isfinite(z) or not floor <= z <= ceiling for z in levels)
            or any(b-a < separation-1e-9 for a, b in zip(levels, levels[1:]))):
        raise RuntimeError('optimized flight levels failed public bounds')
    return commands, {'model': 'joint-altitude-reference-tracking@2', 'status': 'OPTIMAL',
                      'objective': value, 'reference_levels_m': reference,
                      'terrain_floor_m': floor, 'minimum_separation_m': separation,
                      'levels': commands, 'probability_calibrated': False}
