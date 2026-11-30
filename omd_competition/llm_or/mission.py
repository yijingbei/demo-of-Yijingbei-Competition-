"""Mission utility and control availability from public/owned DTOs only."""
import math

from .state import live_units, contact_domain, weapon_options


def control_status(brief, obs):
    own = obs['own_entities']
    endpoints = [u for u in own if u.get('communication_state', {}).get('is_controller_endpoint') is True]
    declared = brief.get('communication_contract', {}).get('controller_endpoint_ref')
    # Live owned telemetry is authoritative when an old brief labels another site.
    if not endpoints and declared:
        endpoints = [u for u in own if u['entity_id'] == declared]

    def available(unit):
        return (unit.get('lifecycle_state', 'active') in {'active', 'degraded'}
                and unit.get('capability_flags', {}).get('communication', True)
                and unit.get('communication_state', {}).get('state') != 'unavailable')

    return {'available': not endpoints or any(available(u) for u in endpoints),
            'declared_endpoint_ref': declared,
            'observed_endpoints': [{k: u[k] for k in ('entity_id', 'position_m', 'health', 'lifecycle_state',
                                                       'communication_state') if k in u} for u in endpoints],
            'semantics': 'owned endpoint telemetry; absence of evidence is not a link failure'}


def score_weights(brief):
    return {c['kind']: c['weight'] for c in brief.get('score_components', [])
            if c.get('direction') == 'maximize'}


def asset_risk(brief, obs, contact, estimate):
    """Closest approach over 180 s, a ranking proxy rather than enemy intent."""
    position = estimate['position_m'] if estimate else contact['estimated_position_m']
    velocity = estimate['velocity_mps'] if estimate and estimate.get('motion_fitted') else [0., 0., 0.]
    sites = [(s['position_m'], s.get('weight', 1.)) for s in brief.get('protected_facilities', [])]
    for endpoint in control_status(brief, obs)['observed_endpoints']:
        if endpoint.get('lifecycle_state', 'active') in {'active', 'degraded'}:
            sites.append((endpoint['position_m'], 4.))
    if not sites:
        sites = [(brief.get('objective_m', [0., 0., 0.]), 1.)]
    vv = sum(v*v for v in velocity[:2])
    risks = []
    for site, weight in sites:
        relative = [position[i]-site[i] for i in (0, 1)]
        t = max(0., min(180., -sum(relative[i]*velocity[i] for i in (0, 1))/vv)) if vv > 1e-6 else 0.
        closest = math.hypot(*(relative[i]+velocity[i]*t for i in (0, 1)))
        risks.append(min(1., weight/3.) * math.exp(-closest/2500.) / (1.+t/180.))
    return max(risks, default=0.)


def shot_utility(brief, obs, contact, weapon, goal, flight, estimate, committed):
    """A declared one-round surrogate. It is not the full game value function.

    Diminishing nominal effect discourages redundant simultaneous shots. An
    inventory opportunity cost grows when the published cohort exceeds stock.
    LLM priority, reserves, target restrictions and salvo caps stay binding.
    """
    weights = score_weights(brief)
    domain = contact_domain(contact)
    hit = min(1., max(0., weapon.get('nominal_hit_probability', .5)))
    hits = max(1, weapon.get('minimum_hits_to_disable_reference_target', 1))
    effect = hit/hits
    marginal = effect * (1.-effect)**committed
    half = brief.get('performance_scoring', {}).get('contact_to_neutralization_half_life_ticks', {}).get(domain, 90.)
    timely = 2.**(-flight/max(1., half))
    risk = asset_risk(brief, obs, contact, estimate)
    benefit = marginal * (weights.get('neutralization', .2)
        + weights.get('interception_timeliness', .2)*timely
        + (weights.get('facilities', .3)+weights.get('protection', .05)
           + weights.get('graded_protection', .05))*2*risk)
    stock = 0
    for own in live_units(brief, obs):
        refs = {w['ammunition_ref'] for w in weapon_options(brief, own['entity_id'])
                if domain in w['target_domains']}
        stock += sum(own.get('ammunition', {}).get(ref, 0) for ref in refs)
    cohort = max(1, brief.get('planned_threat_counts', {}).get(domain, 1))
    scarcity = min(2., cohort/max(1, stock))
    opportunity = weights.get('ammunition_efficiency', .1)*scarcity
    # A preferred weapon is a soft choice, unlike explicit reserves/ceasefire.
    preference = .02 if goal.preferred_weapon_ref and goal.preferred_weapon_ref != weapon['weapon_ref'] else 0.
    net = min(5., goal.priority)*benefit-opportunity-preference
    return {'net_utility': net, 'marginal_nominal_effect': marginal,
            'asset_risk_proxy': risk, 'timeliness_proxy': timely,
            'ammunition_opportunity_cost': opportunity,
            'model': 'public-mission-marginal-utility@1', 'probability_calibrated': False}
