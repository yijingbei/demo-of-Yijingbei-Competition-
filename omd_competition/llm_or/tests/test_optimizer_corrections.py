"""Regression tests for failures observed in complete public demo episodes."""
from copy import deepcopy
import math
import unittest

from omd_competition.llm_or.executor import OptimizationExecutor
from omd_competition.llm_or.flight_levels import optimize_flight_levels
from omd_competition.llm_or.goals import parse_plan
from omd_competition.llm_or.kinematics import intercept_time, shot_feasibility
from omd_competition.llm_or.memory import ExecutionMemory
from omd_competition.llm_or.mission import control_status, shot_utility
from omd_competition.llm_or.planner import planning_context
from omd_competition.llm_or.planning_budget import BudgetAwarePlanScheduler
from omd_competition.llm_or.state import live_units, platform_air, weapon_options
from omd_competition.llm_or.tests.test_strategy import fixture, PlanSource


class SchedulerCorrectionTests(unittest.TestCase):
    def test_pacing_keeps_original_authority_without_forcing_twenty_tick_calls(self):
        brief, obs, data = fixture()
        source = PlanSource(data)
        scheduler = BudgetAwarePlanScheduler(source, 100)
        for tick in range(100):
            obs['tick'] = tick
            plan = scheduler.get(brief, obs, {})
            self.assertEqual(plan.goals[0].valid_until_tick, 100)
            self.assertFalse(scheduler.recovery_active)
        self.assertEqual(source.ticks, [0])
        obs['tick'] = 100
        scheduler.get(brief, obs, {})
        self.assertEqual(source.ticks, [0, 100])

    def test_budget_pacing_does_not_extend_expired_fire_authority(self):
        brief, obs, data = fixture()
        source = PlanSource(data)
        scheduler = BudgetAwarePlanScheduler(source, 100)
        scheduler.get(brief, obs, {})
        source.api_seconds = 1190.
        obs['tick'] = 101
        plan = scheduler.get(brief, obs, {})
        self.assertTrue(all(g.engagement_mode == 'cease_fire' for g in plan.goals))
        self.assertEqual(source.usage['calls'], 1)

    def test_observed_endpoint_overrides_legacy_label_and_blackout_skips_api(self):
        brief, obs, data = fixture()
        endpoint = obs['own_entities'][-1]
        endpoint['communication_state'] = {'is_controller_endpoint': True, 'state': 'unavailable'}
        endpoint['lifecycle_state'] = 'destroyed'
        source = PlanSource(data)
        scheduler = BudgetAwarePlanScheduler(source, 100)
        status = control_status(brief, obs)
        self.assertEqual(status['observed_endpoints'][0]['entity_id'], endpoint['entity_id'])
        self.assertFalse(status['available'])
        scheduler.get(brief, obs, {})
        self.assertEqual(source.usage['calls'], 0)
        endpoint['lifecycle_state'] = 'active'
        endpoint['communication_state']['state'] = 'available'
        obs['tick'] = 1
        scheduler.get(brief, obs, {})
        self.assertEqual(source.usage['calls'], 1)


class InterceptionTests(unittest.TestCase):
    def test_no_positive_root_is_not_replaced_by_static_distance(self):
        self.assertIsNone(intercept_time([4000., 0., 0.], [80., 0., 0.], 60.))
        self.assertAlmostEqual(intercept_time([2000., 0., 0.], [-40., 0., 0.], 60.), 20.)
        self.assertIsNone(intercept_time([100., 0., 0.], [60., 0., 0.], 60.))

    def test_nominal_range_does_not_override_missile_lifetime(self):
        own = {'position_m': [0., 0., 100.]}
        contact = {'estimated_position_m': [4500., 0., 100.]}
        weapon = {'missile_cruise_speed_mps': 60., 'missile_max_flight_ticks': 83}
        moving = {'position_m': contact['estimated_position_m'], 'velocity_mps': [30., 0., 0.], 'motion_fitted': True}
        self.assertEqual(shot_feasibility(own, contact, weapon, moving)['reason'], 'missile_lifetime')
        moving['velocity_mps'][0] = -30.
        self.assertIsNone(shot_feasibility(own, contact, weapon, moving)['reason'])

    def test_executor_does_not_fire_beyond_published_lifetime(self):
        brief, obs, data = fixture('ie-13-deep-strike')
        for own in live_units(brief, obs):
            if platform_air(brief, own['entity_id']):
                for weapon in weapon_options(brief, own['entity_id']):
                    weapon['missile_max_flight_ticks'] = 1
        executor = OptimizationExecutor(brief)
        batch = executor.act(obs, parse_plan(data, brief, obs))
        self.assertTrue(all(not platform_air(brief, a['entity_id']) for a in batch['discrete_actions']))
        self.assertGreater(executor.last_diagnostics['rejected_pairs'].get('missile_lifetime', 0), 0)


class ExecutionAndContextTests(unittest.TestCase):
    def test_unknown_launch_is_backed_off_without_marking_target_dead(self):
        brief, obs, data = fixture()
        executor = OptimizationExecutor(brief)
        batch = executor.act(obs, parse_plan(data, brief, obs))
        self.assertTrue(batch['discrete_actions'])
        first = batch['discrete_actions'][0]
        obs['tick'] = 2
        for contact in obs['organic_contacts']:
            contact['observed_tick'] = 2
        executor.observe(obs)
        memory = executor.memory
        self.assertTrue(memory.retry_blocked(first['entity_id'], first['payload']['weapon_ref'], first['payload']['contact_id'], 2))
        again = executor.act(obs, parse_plan(data, brief, obs))
        self.assertFalse(any(a['entity_id'] == first['entity_id']
                             and a['payload'] == first['payload'] for a in again['discrete_actions']))
        feedback = memory.snapshot()['submission_feedback']
        self.assertTrue(all(f['target_state'] == 'unknown' for f in feedback))
        self.assertTrue(all(f['retry_after_tick'] > 2 for f in feedback))

    def test_own_ammunition_decrement_confirms_launch_and_clears_backoff(self):
        brief, obs, data = fixture()
        executor = OptimizationExecutor(brief)
        first = executor.act(obs, parse_plan(data, brief, obs))['discrete_actions'][0]
        uid, ref, cid = first['entity_id'], first['payload']['weapon_ref'], first['payload']['contact_id']
        own = next(u for u in obs['own_entities'] if u['entity_id'] == uid)
        weapon = next(w for w in weapon_options(brief, uid) if w['weapon_ref'] == ref)
        obs['tick'] = 1
        own['ammunition'][weapon['ammunition_ref']] -= 1
        executor.observe(obs)
        self.assertGreater(executor.memory.confirmed_launches, 0)
        self.assertFalse(executor.memory.retry_blocked(uid, ref, cid, 1))

    def test_actual_context_includes_motion_energy_comms_and_scoring(self):
        brief, obs, _ = fixture()
        own = obs['own_entities'][0]
        own.update(energy=.42, communication_state={'state': 'available', 'is_controller_endpoint': False})
        cid = obs['organic_contacts'][0]['contact_id']
        motion = {cid: {'position_m': [1., 2., 100.], 'velocity_mps': [10., 0., 0.], 'motion_fitted': True}}
        context = planning_context(brief, obs, {'contact_motion': motion}, None)
        self.assertEqual(context['observation']['own_entities'][0]['energy'], .42)
        self.assertIn('communication_state', context['observation']['own_entities'][0])
        self.assertIn('score_components', context['public_brief'])
        self.assertIn('performance_scoring', context['public_brief'])
        self.assertIn('public_fire_feasibility', context)
        self.assertEqual(context['execution_memory']['contact_motion'], motion)
        self.assertEqual(set(context['public_brief']['own_weapon_options']), {u['entity_id'] for u in live_units(brief, obs)})
        local_obs = deepcopy(obs)
        local_obs['organic_contacts'] = []
        nav = planning_context(brief, local_obs, {}, None)['public_brief']['navigation_map']
        self.assertIn('omitted_distant_regions', nav)
        self.assertLess(sum(len(r['coordinates_m']) for r in nav['land_regions']),
                        sum(len(r['coordinates_m']) for r in brief['navigation_map']['land_regions']))
        self.assertTrue(any(r['id'] == 'terrain.land.000' for r in nav['land_regions']))
        self.assertNotIn('attack_deployment_summary', context['public_brief'])


class AltitudeAndUtilityTests(unittest.TestCase):
    def test_aircraft_are_not_automatically_dropped_from_eight_hundred_to_seventy(self):
        brief, obs, _ = fixture()
        levels, diagnostics = optimize_flight_levels(brief, obs)
        self.assertTrue(levels)
        self.assertGreaterEqual(min(levels.values()), 700.)
        self.assertEqual(diagnostics['model'], 'joint-altitude-reference-tracking@2')
        self.assertTrue(all(math.isfinite(h) for h in levels.values()))

    def test_explicit_three_dimensional_llm_waypoint_is_honoured(self):
        brief, obs, data = fixture()
        plan = parse_plan(data, brief, obs)
        uid = next(u['entity_id'] for u in live_units(brief, obs) if platform_air(brief, u['entity_id']))
        row = next(g for g in data['goals'] if g['unit_id'] == uid)
        row.update(goal_type='waypoint', position_m=[2000., 2000., 1200.])
        plan = parse_plan(data, brief, obs)
        levels, _ = optimize_flight_levels(brief, obs, plan.by_unit())
        self.assertEqual(levels[uid], 1200.)

    def test_additional_shot_has_less_marginal_utility_and_can_be_held(self):
        brief, obs, data = fixture()
        goal = parse_plan(data, brief, obs).goals[0]
        weapon = weapon_options(brief, goal.unit_id)[0]
        contact = obs['organic_contacts'][0]
        first = shot_utility(brief, obs, contact, weapon, goal, 200., None, 0)
        third = shot_utility(brief, obs, contact, weapon, goal, 200., None, 2)
        self.assertGreater(first['net_utility'], third['net_utility'])
        self.assertLess(third['net_utility'], 0.)


if __name__ == '__main__':
    unittest.main()
