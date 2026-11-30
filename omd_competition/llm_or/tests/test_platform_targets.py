"""Flights remain observable hazards, but never native platform fire targets."""
from copy import deepcopy
import unittest

from omd_competition.llm_or.executor import OptimizationExecutor
from omd_competition.llm_or.goals import parse_plan
from omd_competition.llm_or.planner import planning_context
from omd_competition.llm_or.planning_budget import BudgetAwarePlanScheduler
from omd_competition.llm_or.resilience import normalized_plan
from omd_competition.llm_or.tests.test_strategy import fixture, PlanSource
from omd_competition.llm_or.tracks import PublicTracks


class PlatformTargetTests(unittest.TestCase):
    def test_flight_hazards_are_visible_to_llm_but_never_fire_candidates(self):
        brief, obs, data = fixture()
        for contact in obs['organic_contacts']:
            contact['estimated_contact_kind'] = 'flight'
        executor = OptimizationExecutor(brief)
        batch = executor.act(obs, parse_plan(data, brief, obs))
        self.assertEqual(batch['discrete_actions'], [])
        self.assertGreater(executor.last_diagnostics['rejected_pairs']['non_platform_flight_contact'], 0)
        context = planning_context(brief, obs, executor.context_memory(), None)
        self.assertTrue(all(not ids for ids in context['compatible_target_ids_by_unit'].values()))
        self.assertTrue(context['observation']['organic_contacts'])
        self.assertEqual(context['observation']['organic_contacts'][0]['estimated_contact_kind'], 'flight')

    def test_exclusive_flight_instruction_is_rejected_and_isolated_on_wire_repair(self):
        brief, obs, data = fixture()
        contact = obs['organic_contacts'][0]
        contact['estimated_contact_kind'] = 'flight'
        data['goals'][0].update(goal_type='intercept', engagement_mode='engage', target_id=contact['contact_id'])
        with self.assertRaisesRegex(ValueError, 'flight contact'):
            parse_plan(data, brief, obs)
        normalized, changes = normalized_plan(data, brief, obs)
        plan = parse_plan(normalized, brief, obs)
        self.assertEqual(plan.goals[0].engagement_mode, 'cease_fire')
        self.assertEqual(normalized['goals'][1:], data['goals'][1:])
        self.assertTrue(changes)

    def test_flight_handle_churn_does_not_force_more_llm_calls(self):
        brief, obs, data = fixture()
        obs['organic_contacts'][0]['estimated_contact_kind'] = 'flight'
        source = PlanSource(data)
        scheduler = BudgetAwarePlanScheduler(source, 100)
        for tick in range(100):
            obs['tick'] = tick
            obs['organic_contacts'][0]['contact_id'] = 'public.flight.'+str(tick)
            scheduler.get(brief, obs, {})
        self.assertEqual(source.ticks, [0])

    def test_platform_and_flight_at_same_coordinates_never_share_identity_or_reservations(self):
        tracks = PublicTracks()
        for tick in range(6):
            template = {'estimated_position_m': [tick*10., 100., 100.], 'estimated_domain': 'air',
                'observed_tick': tick, 'age_ticks': 0, 'detected': True, 'confirmed': True,
                'track_quality': 1., 'confidence': 1.}
            platform = {**deepcopy(template), 'contact_id': 'public.platform', 'observer_entity_id': 'own.sensor.a',
                        'estimated_contact_kind': 'platform'}
            flight = {**deepcopy(template), 'contact_id': 'public.flight', 'observer_entity_id': 'own.sensor.b',
                      'estimated_contact_kind': 'flight'}
            tracks.observe({'tick': tick, 'organic_contacts': [platform, flight], 'shared_contacts': []})
        self.assertNotEqual(tracks.key('public.platform'), tracks.key('public.flight'))
        self.assertNotEqual(tracks.budget_key('public.platform'), tracks.budget_key('public.flight'))


if __name__ == '__main__':
    unittest.main()
