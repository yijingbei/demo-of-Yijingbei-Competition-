"""Conservative interception admission from participant contact histories.

Constant velocity and nominal missile speed are feasibility approximations,
never native launch authorization or a calibrated probability of a hit.
"""
import math


def intercept_time(relative, velocity, speed):
    """Smallest nonnegative root of |r + v*t| = speed*t; None if none."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError('positive finite interception speed required')
    a = sum(v*v for v in velocity) - speed*speed
    b = 2*sum(r*v for r, v in zip(relative, velocity))
    c = sum(r*r for r in relative)
    if c < 1e-9:
        return 0.
    if abs(a) < 1e-9:
        return -c/b if b < -1e-9 else None
    delta = b*b - 4*a*c
    if delta < 0:
        return None
    # Stable quadratic roots avoid cancellation for near-linear pursuit.
    q = -.5 * (b + math.copysign(math.sqrt(delta), b))
    roots = [q/a, c/q] if abs(q) > 1e-12 else [-b/(2*a)]
    positive = [t for t in roots if math.isfinite(t) and t >= 0]
    return min(positive) if positive else None


def shot_feasibility(own, contact, weapon, estimate=None):
    fitted = bool(estimate and estimate.get('motion_fitted'))
    position = estimate['position_m'] if fitted else contact['estimated_position_m']
    velocity = estimate['velocity_mps'] if fitted else [0., 0., 0.]
    speed = weapon['missile_cruise_speed_mps']
    flight = intercept_time([position[i]-own['position_m'][i] for i in range(3)], velocity, speed)
    # One native tick for submission plus a small terminal manoeuvre margin.
    margin = max(2., contact.get('position_uncertainty_m', 0.) / speed)
    lifetime = weapon['missile_max_flight_ticks']
    reason = ('no_future_intercept' if flight is None else
              'missile_lifetime' if flight + margin > lifetime else None)
    return {'reason': reason, 'intercept_seconds': flight,
            'flight_margin_seconds': margin, 'missile_lifetime_seconds': lifetime,
            'motion_fitted': fitted,
            'model': 'public-constant-velocity-interception@1'}
