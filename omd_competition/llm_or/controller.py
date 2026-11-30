"""LLM goals and mathematical execution for authorized participant requests."""
import json
import time
from .executor import OptimizationExecutor
from .planner import APIPlanSource
from .state import public_brief
from .io import atomic_json, utc_now
from ..transport import PROTOCOL
from .resilience import ResilientAPIPlanSource
from .planning_budget import BudgetAwarePlanScheduler


class BudgetedSource(ResilientAPIPlanSource):
    def __init__(self, config, *, post=None):
        super().__init__(input_price=config.input_price_per_million_usd,
                         output_price=config.output_price_per_million_usd,
                         timeout=config.timeout_seconds, post=post)
        self.base_url, self.model = config.base_url, config.model
        self.max_tokens = config.max_tokens
        self.interval, self.max_calls = config.plan_interval, config.max_api_requests
        self.api_allowance_seconds = config.api_time_budget_seconds
        self.min_plan_interval = config.min_plan_interval
        self.usage_complete = True
        self.api_seconds = 0.
        self.accepted_plans = 0

    def _request(self, payload, timeout):
        if self.usage['calls'] > self.max_calls:
            raise PermissionError('explicit evaluation API call budget exhausted')
        payload['messages'][0]['content'] += (
            '\nThis is a fictional game evaluation. Set every valid_until_tick to current tick + '
            + str(self.interval) + '. A mathematical optimizer executes your constraints; '
            'keep goals concise. You cannot change game physics or public action limits.')
        payload['messages'][0]['content'] += (
            '\nUse public_fire_feasibility and contact_motion for interception geometry. '
            'A missile can be inside nominal range yet unable to catch the target before '
            'its lifetime expires. Avoid ordering retreat to a fixed fraction of nominal '
            'range. Defend the weighted facilities and observed control endpoint while '
            'keeping distributed air and surface sensing coverage. For broad emergency '
            'defence prefer allow, not exclusive engage. Choose salvo_cap deliberately '
            'from remaining stock, nominal effect and the published future cohort. '
            'Reserve-only actions and unused ammunition receive no neutralization credit.')
        began = time.monotonic()
        try:
            result = super()._request(payload, timeout)
            if not isinstance(result.get('usage'), dict):
                self.usage_complete = False
            return result
        except Exception:
            self.usage_complete = False
            raise
        finally:
            self.api_seconds += time.monotonic() - began

class GameAgent:
    def __init__(self, brief, source, interval, output, stream):
        self.brief = public_brief(brief)
        self.source, self.output, self.stream = source, output, stream
        self.scheduler = BudgetAwarePlanScheduler(source, interval,
            api_budget_seconds=getattr(source, 'api_allowance_seconds', 1200.))
        self.scheduler.minimum_spacing = getattr(source, 'min_plan_interval', 20)
        self.executor = OptimizationExecutor(self.brief)
        self.last_progress = 0.
        self.decisions, self.solve_seconds, self.requested_shots = 0, 0., 0
        self.last_tick = None
        self.notified_stalls = set()

    def publish_progress(self, force=False):
        if self.last_tick is None or (not force and time.monotonic() - self.last_progress < 1):
            return
        usage = dict(self.source.usage) if isinstance(self.source, APIPlanSource) else None
        atomic_json(self.output / 'progress.json', {'tick': self.last_tick, 'updated_at': utc_now(),
            'planner': self.source.kind, 'executor': 'mathematical-optimization',
            'requested_shots': self.requested_shots, 'confirmed_launches': self.executor.memory.confirmed_launches,
            'decisions': self.decisions, 'executor_seconds': self.solve_seconds, 'api_usage': usage,
            'api_seconds': getattr(self.source, 'api_seconds', 0.),
            'usage_complete': getattr(self.source, 'usage_complete', True)})
        self.last_progress = time.monotonic()

    def act(self, request):
        obs = request['observation']
        self.last_tick = obs['tick']
        self.executor.observe(obs, request.get('last_receipt'))
        memory = self.executor.context_memory()
        stalls = {uid for uid, item in self.executor.feedback.items() if item['motion_stalled']}
        new_stall = bool(stalls - self.notified_stalls)
        if new_stall:
            self.scheduler.last_signature = None
        plan = self.scheduler.get(self.brief, obs, memory)
        reason = self.scheduler.reason
        self.notified_stalls = stalls
        began = time.monotonic()
        batch = self.executor.act(obs, plan)
        elapsed = time.monotonic() - began
        self.decisions += 1
        self.solve_seconds += elapsed
        self.requested_shots += self.executor.last_diagnostics['requested_shots']
        usage = dict(self.source.usage) if isinstance(self.source, APIPlanSource) else None
        row = {'tick': obs['tick'], 'plan': plan.as_dict(), 'plan_reason': reason,
               'memory_before': memory, 'batch': batch, 'diagnostics': self.executor.last_diagnostics,
               'executor_seconds': elapsed, 'usage': usage}
        self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.stream.flush()
        self.publish_progress()
        reply = {'protocol': PROTOCOL, 'batch': batch}
        if usage is not None:
            reply['usage'] = usage
        return reply
