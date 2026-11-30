"""Finite assignment and short-horizon movement for IE game DTOs only.

Uses pure-Python assignment with independent objective verification. No rule-policy executor,
organizer state, learned checkpoint or real-device interface is used.
"""
from collections import Counter
import math
from types import SimpleNamespace
from collections import deque

from .kinematics import shot_feasibility
from .mission import control_status, shot_utility
from .tracks import PublicTracks
from .flight_levels import optimize_flight_levels
from .beliefs import FlightBeliefMemory
from .navigation import optimize_motion, angle_delta

from .optimization.model import AssignmentProblem, Edge
from .optimization.solvers import MatchingSolver, Status, validate_result
from .actions import navigation_batch
from omd_competition.coastal_navigation import CoastalRouter
from .goals import parse_plan
from .memory import ExecutionMemory
from .state import (contacts, fire_candidates, live_units,
                                        platform_air, speed_limit, weapon_options)


class OptimizationExecutor:
    def __init__(self, brief, budget=.03):
        self.brief = brief
        self.solver = MatchingSolver()
        self.router = CoastalRouter(brief.get('navigation_map', {}).get('land_regions', []))
        self.last_diagnostics = {}
        self.tracks = PublicTracks()
        self.memory = FlightBeliefMemory(brief, self.tracks)
        self.motion_samples, self.feedback = {}, {}

    def observe(self, obs, receipt=None):
        if self.tracks.last_tick == obs['tick']:
            return
        self.tracks.observe(obs)
        self.memory.observe(obs, receipt)
        for own in live_units(self.brief, obs):
            uid = own['entity_id']
            history = self.motion_samples.setdefault(uid, deque(maxlen=12))
            history.append((obs['tick'], tuple(own['position_m']), own['heading_deg']))
            last = self.last_diagnostics.get('navigation', {}).get(uid, {})
            stalled = (len(history) >= 10 and history[-1][0] - history[0][0] >= 8
                       and last.get('needs_motion', False)
                       and max(math.dist(h[1], history[0][1]) for h in history) < .5
                       and max(abs(angle_delta(h[2], history[0][2])) for h in history) < 1.)
            self.feedback[uid] = {'motion_stalled': bool(stalled),
                                  'no_static_route': last.get('no_static_route', False)}

    def context_memory(self):
        return {**self.memory.snapshot(), 'contact_associations': self.tracks.snapshot(),
                'contact_motion': self.tracks.motion_snapshot(),
                'navigation_feedback': dict(self.feedback)}

    def _assignment(self, obs, goals):
        units = live_units(self.brief, obs)
        own = {u['entity_id']: u for u in units}
        visible = {c['contact_id']: c for c in contacts(obs)}
        policies = {uid: {w['weapon_ref']: w for w in weapon_options(self.brief, uid)} for uid in own}
        committed = Counter(self.tracks.budget_key(s['contact_id']) for s in self.memory.shots.values())
        pending = {s['unit_id'] for s in self.memory.shots.values() if s['status'] == 'pending'}
        pending_ammo = Counter((s['unit_id'], s['ammunition_ref']) for s in self.memory.shots.values()
                               if s['status'] == 'pending')
        eligible, rejected = [], Counter()
        control_available = control_status(self.brief, obs)['available']
        for original in fire_candidates(self.brief, obs):
            row = dict(original)
            uid, cid, ref = row['unit_id'], row['contact_id'], row['weapon_ref']
            goal, weapon = goals[uid], policies[uid][ref]
            reason = row['reason']
            if reason is None and not control_available:
                reason = 'owned_controller_unavailable'
            if reason is None and goal.engagement_mode == 'cease_fire':
                reason = 'llm_cease_fire'
            if reason is None and goal.engagement_mode == 'engage' and self.tracks.key(goal.target_id) != self.tracks.key(cid):
                reason = 'llm_assigned_other_contact'
            if reason is None and uid in pending:
                reason = 'awaiting_execution_receipt'
            if reason is None and self.memory.retry_blocked(uid, ref, cid, obs['tick'], self.tracks.key):
                reason = 'owned_unconfirmed_launch_backoff'
            remaining = own[uid].get('ammunition', {}).get(weapon['ammunition_ref'], 0)
            remaining -= pending_ammo[uid, weapon['ammunition_ref']]
            if reason is None and remaining <= goal.reserve_rounds.get(ref, 0):
                reason = 'llm_ammunition_reserve'
            if reason is None and committed[self.tracks.budget_key(cid)] >= goal.salvo_cap:
                reason = 'llm_inflight_cap'
            if reason is None:
                row['interception'] = shot_feasibility(own[uid], visible[cid], weapon,
                                                       self.tracks.estimate(cid, obs['tick']))
                reason = row['interception']['reason']
            if reason:
                rejected[reason] += 1
            else:
                eligible.append(row)
        slots, priorities, edges, payloads, utilities = [], {}, {}, {}, {}
        # Reparameterize optional assignment as maximizing net mission utility:
        # cost(edge)=R-U(edge); unserved penalty=R. Every edge remains >=0,
        # including those with negative utility, so the exact verifier is valid.
        reward, scale = 100000, 10000
        for track in sorted({self.tracks.budget_key(r['contact_id']) for r in eligible}):
            rows = [r for r in eligible if self.tracks.budget_key(r['contact_id']) == track]
            cap = max(goals[r['unit_id']].salvo_cap for r in rows)-committed[track]
            cap = min(cap, len({r['unit_id'] for r in rows}))
            for index in range(cap):
                tid = f'slot-{len(slots)}'
                slots.append(SimpleNamespace(task_id=tid, mandatory=False))
                priorities[tid] = reward
                for row in rows:
                    uid, ref, cid = row['unit_id'], row['weapon_ref'], row['contact_id']
                    goal, weapon = goals[uid], policies[uid][ref]
                    if committed[track]+index >= goal.salvo_cap:
                        continue
                    estimate = self.tracks.estimate(cid, obs['tick'])
                    utility = shot_utility(self.brief, obs, visible[cid], weapon, goal,
                        row['interception']['intercept_seconds'], estimate, committed[track]+index)
                    cost = reward-round(scale*utility['net_utility'])
                    if cost < 0:
                        raise RuntimeError('mission utility exceeds declared assignment bound')
                    key = uid, tid
                    if key not in edges or cost < edges[key].cost:
                        edges[key] = Edge(uid, tid, obs['tick'], 0, 0., 0, cost, 0)
                        payloads[key] = {'weapon_ref': ref, 'contact_id': cid}
                        utilities[key] = {**utility, **row['interception']}
        ranking = {t: max((reward-e.cost for e in edges.values() if e.task_id == t), default=0)
                   for t in priorities}
        keep = set(sorted(priorities, key=lambda t: (-ranking[t], t))[:16])
        slots = [s for s in slots if s.task_id in keep]
        priorities = {t: v for t, v in priorities.items() if t in keep}
        edges = {k: v for k, v in edges.items() if k[1] in keep}
        agents = [SimpleNamespace(agent_id=uid) for uid in sorted(own)]
        problem = AssignmentProblem(SimpleNamespace(agents=agents, tasks=slots),
                                    SimpleNamespace(task_priorities=priorities), edges, [],
                                    {a.agent_id: 0 for a in agents}, 1, 0,
                                    travel_model='public-mission-interception-slots@2')
        result = self.solver.solve(problem)
        validate_result(problem, result)
        if result.status not in (Status.FEASIBLE, Status.OPTIMAL):
            raise RuntimeError('game action optimization did not find a feasible assignment')
        fires = [(uid, payloads[uid, tid]) for uid, tid in result.assignments.items()]
        valid = {(r['unit_id'], r['weapon_ref'], r['contact_id']) for r in eligible}
        if any((uid, p['weapon_ref'], p['contact_id']) not in valid for uid, p in fires):
            raise RuntimeError('optimized game action failed public validation')
        return fires, {'assignment': result.as_dict(), 'eligible_pairs': len(eligible),
            'rejected_pairs': dict(rejected), 'candidate_slots': len(slots),
            'selected_shot_utility': {uid: utilities[uid, tid] for uid, tid in result.assignments.items()},
            'contact_associations': self.tracks.snapshot(),
            'objective_version': 'public-mission-marginal-utility@12'}


    def _movement(self, own, goal, visible):
        uid, pos = own['entity_id'], own['position_m']
        air = platform_air(self.brief, uid)
        target = goal.position_m or pos
        if goal.goal_type in {'intercept', 'track'}:
            center = visible[goal.target_id]['estimated_position_m']
            estimate = self.tracks.estimate(goal.target_id, self.tracks.last_tick)
            if estimate and estimate['motion_fitted'] and goal.goal_type == 'intercept':
                lead = min(20., math.dist(pos, estimate['position_m'])/max(1., speed_limit(self.brief, uid)))
                center = [estimate['position_m'][i]+estimate['velocity_mps'][i]*lead for i in range(3)]
            delta = [pos[i] - center[i] for i in (0, 1)]
            distance = math.hypot(*delta)
            radius = min(max(distance, max(0., goal.standoff_m - goal.radius_m)), goal.standoff_m + goal.radius_m)
            target = [center[i] + delta[i] * radius / max(1e-9, distance) for i in (0, 1)]
        elif math.dist(pos[:2], target[:2]) <= goal.radius_m:
            target = pos
        else:
            distance = math.dist(pos[:2], target[:2])
            target = [target[i] + (pos[i] - target[i]) * goal.radius_m / distance for i in (0, 1)]
        no_route = False
        if not air and math.dist(pos[:2], target[:2]) > 1.:
            route, _ = self.router.route(pos, target)
            no_route = not route
            target = route[0] if route else pos
        physical = speed_limit(self.brief, uid)
        maximum = physical * goal.speed_fraction
        heading, speed, diagnostics = optimize_motion(own, target, maximum, air, self.router, physical)
        altitude = (self.brief['defence'].get('aircraft_flight_levels_m', {}).get(uid, pos[2]) if air else pos[2])
        return {'heading_deg': heading, 'speed_mps': speed, 'altitude_m': altitude}, {**diagnostics, 'no_static_route': no_route}

    def propose(self, obs, plan):
        """Query against known history; proposing a command never reserves it."""
        self.observe(obs)
        plan = parse_plan(plan.as_dict(), self.brief, obs)
        goals = plan.by_unit()
        fires, diagnostics = self._assignment(obs, goals)
        visible = {c['contact_id']: c for c in contacts(obs)}
        payloads, navigation = {}, {}
        for own in live_units(self.brief, obs):
            uid = own['entity_id']
            if own.get('capability_flags', {}).get('dynamics', True):
                payloads[uid], navigation[uid] = self._movement(own, goals[uid], visible)
        levels, flight_diagnostics = optimize_flight_levels(self.brief, obs, goals)
        for uid, height in levels.items():
            if uid in payloads:
                payloads[uid]['altitude_m'] = height
                navigation[uid]['flight_levels'] = flight_diagnostics
        if not control_status(self.brief, obs)['available']:
            payloads, fires = {}, []
        batch = navigation_batch(obs, payloads, fires)
        self.last_diagnostics = {**diagnostics, 'requested_shots': len(fires), 'navigation': navigation}
        return batch

    def act(self, obs, plan):
        batch = self.propose(obs, plan)
        self.memory.record_submission(obs, batch)
        return batch
