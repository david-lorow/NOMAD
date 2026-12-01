import spidev
#IntEnum instead of Enum to make sure Speed.STOP == 1515 and int() casting is possible
from enum import IntEnum
import struct
import threading
import time

#The STM32 stops the motor after 250 ms without a command, so keep resending it
SEND_INTERVAL_S = 0.02
TARGET_TIMEOUT_S = 1.0

#Spi setup, all communication will be 4 byte floats
spi = spidev.SpiDev()
spi.open(0, 0)             # Pi SPI0, CE0
spi.mode = 0
spi.max_speed_hz = 100_000

#Same values understood by the STM32
class Direction(IntEnum):
    RIGHT_MAX = 1999
    CENTER = 1555
    LEFT_MAX = 1111

class Speed(IntEnum):
    FORWARD_MAX = 1605
    FORWARD_MED = 1545
    CRAWL = 1540
    STOP = 1515
    REVERSE = 1425


#Get user input
def speed_select(user: str) -> Speed:
    match user.strip().lower():
        case "stop":
            return Speed.STOP
        case "crawl":
            return Speed.CRAWL
        case "forward":
            return Speed.FORWARD_MED
        case "max":
            return Speed.FORWARD_MAX
        case "reverse":
            return Speed.REVERSE
        case _:
            raise ValueError("Invalid speed command")

#Talking with the STM
def talk(value: float) -> float:
    tx = list(struct.pack("<f", value))
    rx = spi.xfer2(tx)
    return struct.unpack("<f", bytes(rx))[0]

def read_only() -> float:
    return talk(0.0)

#Runs in the background so the speed is held while input() is waiting.
#Once started, this is the only thread that uses SPI.
def heartbeat():
    global d_current
    while not shutdown.is_set():
        d_current = talk(d_target)
        shutdown.wait(SEND_INTERVAL_S)

#Initial values/examples
user_str = "stop"
user_sp = Speed.STOP
d_target:float = float(Speed.STOP)
d_current:float = read_only()
shutdown = threading.Event()
sender = threading.Thread(target=heartbeat, daemon=True)

print(f"Starting speed: {d_current:.2f}")

try:
    sender.start()
    while True:
        user_str = input("What should be the new speed?\n")
        if not sender.is_alive():
            print("SPI sending stopped, exiting")
            break
        try:
            user_sp = speed_select(user_str)
        except ValueError as e:
            print(e)
            continue
        d_target = float(user_sp.value)
        print(f"{d_target}")

        #Crawl switches between two pulse widths, so there is no single value to wait for
        if user_sp == Speed.CRAWL:
            print("Crawling, type stop to end")
            continue

        #Loading
        deadline = time.monotonic() + TARGET_TIMEOUT_S
        while abs(d_current - d_target) > 0.01 and time.monotonic() < deadline:
            time.sleep(SEND_INTERVAL_S) #1 PWM cycle passes
            print(f"Current speed: {d_current:.2f}")

        if abs(d_current - d_target) > 0.01:
            print("Target not reached, check the STM32 link. Stopping")
            d_target = float(Speed.STOP)
        else:
            print(f"Target met: {d_current:.2f}")

except (KeyboardInterrupt, EOFError):
    print("\nExiting...")

finally:
    shutdown.set()
    if sender.is_alive():
        sender.join()
    try:
        talk(float(Speed.STOP))
    finally:
        spi.close()
