import pigpio

pi = pigpio.pi()
if not pi.connected:
    raise RuntimeError("Could not connect to pigpiod")

# pi.set_PWM_frequency(GPIO_PIN, 50)
# pi.set_PWM_range(GPIO_PIN, 40000)

# 2.72 % duty is min 0 deg - 544 us
# 12 % duty is max 180 deg - 2400 us

# nope its 500 = 0, 1500 = 90, 2500 = 180
# 1455 is true 90 for shoulder (and maybe hip), 1500 for elbow
# v2: 1450 for waist, 1450 mid for shoulder, 1850 elbow, 1400 wrist

# 5285 max - does some weird send back behaviour


def SetDuty(pin, duty):
    # if duty < 0 or duty > 40000:
    #     print("Duty must be 0-40000")
    #     return

    # pi.set_PWM_dutycycle(GPIO_PIN, duty)
    # sleep(1)
    # pi.set_PWM_dutycycle(GPIO_PIN, 0)

    pi.set_servo_pulsewidth(pin, duty)


while True:
    try:
        pin = int(input("pin: "))
        duty = float(input("duty: "))
        SetDuty(pin, duty)
    except KeyboardInterrupt:
        break
pi.set_servo_pulsewidth(2, 0)
pi.stop()
