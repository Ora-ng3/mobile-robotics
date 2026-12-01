# Robot-side Python: loaded and transpiled by thymio_io.py; do not run on the laptop.
motor_left_target = 0
motor_right_target = 0
timer_period[0] = 100
age = 20
stopped = 1

@onevent
def navcmd(left, right):
    global age, motor_left_target, motor_right_target
    age = 0
    if stopped == 0 and -500 <= left <= 500 and -500 <= right <= 500:
        motor_left_target = left
        motor_right_target = right

@onevent
def navresume():
    global stopped, age
    if button_center == 0:
        stopped = 0
        age = 0

@onevent
def navstop():
    global stopped, motor_left_target, motor_right_target
    stopped = 1
    motor_left_target = 0
    motor_right_target = 0

@onevent
def button_center():
    global button_center, stopped, motor_left_target, motor_right_target
    if button_center == 1:
        stopped = 1
        motor_left_target = 0
        motor_right_target = 0

@onevent
def timer0():
    global age, stopped, motor_left_target, motor_right_target
    if age < 20:
        age += 1
    if age >= 20:
        stopped = 2
        motor_left_target = 0
        motor_right_target = 0
    emit('navstatus', motor_left_target, motor_right_target, stopped,
         prox_horizontal[0], prox_horizontal[1], prox_horizontal[2],
         prox_horizontal[3], prox_horizontal[4], prox_horizontal[5], prox_horizontal[6])
