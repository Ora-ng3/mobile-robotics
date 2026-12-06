"""Robot-side rear docking, combined with the usual calibrated PC motor commands.

The report supplies the measured rear-sensor table. The generated program uses
integer millimetres and one return after interpolation, avoiding tdmclient's
return-inside-for temporary-variable bug. No hardware is accessed by this module.
"""
import numpy as np


def make_robot_program(calibration):
    samples = np.asarray(calibration, float)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 2:
        raise ValueError('Rear calibration needs distance_cm, left_raw, right_raw')
    if not np.isfinite(samples).all():
        raise ValueError('Rear calibration must be finite')
    samples = samples[np.argsort(samples[:, 0])[::-1]]
    distance = np.rint(samples[:, 0]*10).astype(int)
    raw = samples[:, 1:].astype(int)
    if (np.any(np.diff(distance) >= 0) or np.any(np.diff(raw, axis=0) <= 0)
            or np.any(raw < 0) or np.any(raw > 32767)):
        raise ValueError('Distance must decrease as each sensor reading increases')
    # All intermediate arithmetic on the robot must fit signed 16-bit integers.
    widths = np.diff(raw, axis=0)
    drops = -np.diff(distance)[:, None]
    if (np.any(widths*drops+widths//2 > 32767)
            or np.any(raw[0]*drops[0]+widths[0]//2 > 32767)):
        raise ValueError('Rear interpolation would overflow robot integer arithmetic')
    last = len(distance)-1
    return f'''
readings = {raw.ravel().tolist()}
distances = {distance.tolist()}
motor_left_target = 0
motor_right_target = 0
timer_period[0] = 100
age = 0
# Stop codes: 0 running, 1 centre, 2 command timeout, 3 PC stop, 4 startup.
stopped = 4
dock_token = 0
dock_stage = 0
dock_aligned = 0
dock_left = 0
dock_right = 0
dock_settled = 0
dock_ticks = 0
# Docking stays inactive until navdock supplies every measured/configured parameter.
stop_mm = 0
align_mm = 0
search_target = 0
approach_target = 0
turn_target = 0
distance_tolerance = 0
angle_tolerance = 0
stable_updates = 0
maximum_ticks = 0

def distance_mm(raw, side):
    result = distances[{last}]
    if raw <= readings[side]:
        low = readings[side]
        high = readings[2+side]
        result = distances[0] + ((low-raw)*(distances[0]-distances[1]) + (high-low)//2)//(high-low)
    else:
        found = 0
        for i in range({last}):
            if found == 0:
                low = readings[2*i + side]
                high = readings[2*(i+1) + side]
                if raw <= high:
                    drop = distances[i] - distances[i+1]
                    result = distances[i] - ((raw-low)*drop + (high-low)//2)//(high-low)
                    found = 1
    return result

@onevent
def navcmd(left, right):
    global age, dock_stage, motor_left_target, motor_right_target
    age = 0
    if stopped == 0 and dock_stage != 1 and dock_stage != 3 and -500 <= left <= 500 and -500 <= right <= 500:
        if left != 0 or right != 0:
            dock_stage = 0
        motor_left_target = left
        motor_right_target = right

@onevent
def navresume():
    global stopped, age, dock_stage, motor_left_target, motor_right_target
    if button_center == 0 and stopped != 0:
        stopped = 0
        age = 0
        dock_stage = 0
        motor_left_target = 0
        motor_right_target = 0

@onevent
def navstop():
    global stopped, dock_stage, motor_left_target, motor_right_target
    stopped = 3
    dock_stage = 4
    motor_left_target = 0
    motor_right_target = 0

@onevent
def button_center():
    global stopped, dock_stage, motor_left_target, motor_right_target
    if button_center == 1:
        stopped = 1
        dock_stage = 4
        motor_left_target = 0
        motor_right_target = 0

@onevent
def navdock(token, distance, alignment, search, approach, turn, dtol, atol, stable, limit):
    global dock_token, dock_stage, dock_aligned, dock_settled, dock_ticks, age
    global stop_mm, align_mm, search_target, approach_target, turn_target
    global distance_tolerance, angle_tolerance, stable_updates, maximum_ticks
    global motor_left_target, motor_right_target
    # A lost acknowledgement can cause a retry. Never restart the same trial.
    if token != dock_token:
        motor_left_target = 0
        motor_right_target = 0
        if stopped == 0 and button_center == 0:
            if 5 <= distance < alignment <= 70 and 0 < approach <= search <= 500 and 0 < turn <= 500:
                if 0 <= dtol <= 10 and 0 <= atol <= 10 and 1 <= stable <= 100 and 1 <= limit <= 30000:
                    dock_token = token
                    stop_mm = distance
                    align_mm = alignment
                    search_target = search
                    approach_target = approach
                    turn_target = turn
                    distance_tolerance = dtol
                    angle_tolerance = atol
                    stable_updates = stable
                    maximum_ticks = limit
                    dock_stage = 1
                    dock_aligned = 0
                    dock_settled = 0
                    dock_ticks = 0
                    age = 0

@onevent
def prox():
    global dock_left, dock_right, dock_stage, dock_aligned, dock_settled
    global motor_left_target, motor_right_target
    dock_left = distance_mm(prox_horizontal[5], 0)
    dock_right = distance_mm(prox_horizontal[6], 1)
    if stopped == 0 and dock_stage == 1:
        difference = dock_left - dock_right
        if dock_aligned == 0:
            if dock_left <= align_mm and dock_right <= align_mm:
                dock_aligned = 1
        if dock_aligned == 0:
            dock_settled = 0
            if dock_left <= align_mm or dock_right <= align_mm:
                target = -approach_target
            else:
                target = -search_target
            motor_left_target = target
            motor_right_target = target
        elif abs(difference) > angle_tolerance:
            dock_settled = 0
            if difference > 0:
                motor_left_target = -turn_target
                motor_right_target = turn_target
            else:
                motor_left_target = turn_target
                motor_right_target = -turn_target
        elif abs(dock_left-stop_mm) <= distance_tolerance and abs(dock_right-stop_mm) <= distance_tolerance:
            motor_left_target = 0
            motor_right_target = 0
            dock_settled += 1
            if dock_settled >= stable_updates:
                dock_stage = 2
        else:
            dock_settled = 0
            if dock_left + dock_right > 2*stop_mm:
                target = -approach_target
            else:
                target = approach_target
            motor_left_target = target
            motor_right_target = target

@onevent
def timer0():
    global age, stopped, dock_stage, dock_ticks
    global motor_left_target, motor_right_target
    # Diagnostic only: a delayed command must not stop a manually supervised run.
    if age < 32766:
        age += 1
    if dock_stage == 1:
        dock_ticks += 1
        if dock_ticks >= maximum_ticks:
            # A fixed shore may be closer than the chassis can physically reach.
            # The elapsed approach counts as docked and stops both motors locally.
            dock_stage = 2
    if stopped != 0 or dock_stage == 2 or dock_stage == 3:
        motor_left_target = 0
        motor_right_target = 0
    emit('navstatus', motor_left_target, motor_right_target, stopped,
         prox_horizontal[0], prox_horizontal[1], prox_horizontal[2],
         prox_horizontal[3], prox_horizontal[4], prox_horizontal[5], prox_horizontal[6], button_center, age)
    emit('navdockstatus', dock_token, dock_stage, dock_aligned,
         dock_left, dock_right, dock_settled)
'''


def docking_parameters(settings):
    """Convert cm to the integer mm protocol required by robot-side arithmetic."""
    return [round(settings['stop_distance_cm']*10), round(settings['alignment_start_cm']*10),
            settings['search_target'], settings['approach_target'], settings['turn_target'],
            round(settings['distance_tolerance_cm']*10), round(settings['alignment_tolerance_cm']*10),
            settings['stable_updates'], int(np.ceil(settings['timeout_s']*10))]
