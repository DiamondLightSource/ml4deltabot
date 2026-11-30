import numpy as np

DT = 0.00005  # 20 kHz


def minimum_jerk(s):
    return 10*s**3 - 15*s**4 + 6*s**5


def velocity_from_position(pos, dt=DT):
    vel = np.gradient(pos, dt, axis=0)
    return vel


def hold(duration=1.0, start=(0,0,0)):
    t = np.arange(0, duration, DT)
    pos = np.tile(np.array(start), (len(t), 1))
    return t, pos, velocity_from_position(pos)


def move_axis(distance_um=200, duration=1.0, move_time=0.6):
    t = np.arange(0, duration, DT)
    pos = np.zeros((len(t), 3))
    nmove = int(move_time / DT)
    s = np.linspace(0, 1, nmove)
    pos[:nmove, 0] = distance_um * minimum_jerk(s)
    pos[nmove:, 0] = distance_um
    return t, pos, velocity_from_position(pos)


def random_move(duration=1.0, magnitude_um=400):
    t = np.arange(0, duration, DT)
    direction = np.random.randn(3)
    direction /= np.linalg.norm(direction)
    target = direction * magnitude_um
    s = minimum_jerk(np.linspace(0, 1, len(t)))
    pos = np.outer(s, target)
    return t, pos, velocity_from_position(pos)


def line(duration=1.0, amplitude_um=350, freq=1):
    t = np.arange(0, duration, DT)
    direction = np.random.randn(3)
    direction /= np.linalg.norm(direction)
    x = amplitude_um * np.sin(2*np.pi*freq*t)
    pos = np.outer(x, direction)
    return t, pos, velocity_from_position(pos)


def arc(duration=1.0, radius_um=500, angle_deg=180):
    t = np.arange(0, duration, DT)
    theta = np.linspace(0, np.deg2rad(angle_deg), len(t))
    pos = np.column_stack([
        radius_um*np.cos(theta),
        radius_um*np.sin(theta),
        np.zeros_like(theta)])
    pos -= pos[0]
    return t, pos, velocity_from_position(pos)


def spiral(duration=1.0, turns=10, r0=50, r1=800):
    t = np.arange(0, duration, DT)
    theta = np.linspace(0, 2*np.pi*turns, len(t))
    r = np.linspace(r0, r1, len(t))
    pos = np.column_stack([r*np.cos(theta), r*np.sin(theta), np.zeros_like(theta)])
    return t, pos, velocity_from_position(pos)


def helix(duration=1.0, turns=10, radius=500, z_amp=300):
    t = np.arange(0, duration, DT)
    theta = np.linspace(0, 2*np.pi*turns, len(t))
    z = z_amp*np.sin(np.pi*t/duration)
    pos = np.column_stack([radius*np.cos(theta), radius*np.sin(theta), z])
    return t, pos, velocity_from_position(pos)


def raster(duration=1.0, fast_amp=700, slow_amp=300):
    t = np.arange(0, duration, DT)
    x = fast_amp * (2*np.abs(2*((20*t) % 1)-1)-1)
    y = slow_amp * np.linspace(-1, 1, len(t))
    pos = np.column_stack([x, y, np.zeros_like(x)])
    return t, pos, velocity_from_position(pos)


def smooth(duration=1.0):
    t = np.arange(0, duration, DT)
    pos = np.zeros((len(t), 3))
    for ax in range(3):
        for _ in range(4):
            f = np.random.uniform(0.5, 10)
            a = np.random.uniform(50, 300)
            p = np.random.uniform(0, 2*np.pi)
            pos[:, ax] += a*np.sin(2*np.pi*f*t + p)
    return t, pos, velocity_from_position(pos)


def mixed_30s(duration=30.0):
    funcs = [hold, random_move, line, arc, spiral, helix, raster, smooth]
    f = np.random.choice(funcs)
    return f(duration=duration)


CASES = {
    'hold_near_rest': lambda: hold(1.0),
    'hold_far': lambda: hold(1.0, start=(1000,1000,1000)),
    'move_200um': lambda: move_axis(200),
    'move_20um': lambda: move_axis(20),
    'move': random_move,
    'line': line,
    'arc': arc,
    'spiral': spiral,
    'helix': helix,
    'raster': raster,
    'smooth': smooth,
    'hold_30s': lambda: hold(30.0),
    'mixed_30s': mixed_30s,
    'hardware_trajectory': lambda: move_axis(500, duration=12.0, move_time=6.0),
}

if __name__ == '__main__':
    for name, fn in CASES.items():
        t, pos, vel = fn()
        np.savez(f'{name}.npz', t=t, position=pos, velocity=vel)
        print(f'{name}: {pos.shape}')