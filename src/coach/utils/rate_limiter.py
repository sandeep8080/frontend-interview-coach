import time


class RateLimiter:
    def __init__(self, calls_per_min: int = 60) -> None:
        self.limit = (
            60 / calls_per_min
        )  # limit = time limit is the time to wait between the 2 API calls
        self.last_call = None

    def wait(self):
        if self.last_call is not None:
            elapsed_time = time.monotonic() - self.last_call
            sleep_time = self.limit - elapsed_time
            if sleep_time > 0:
                # wait till the sleep_time
                time.sleep(sleep_time)

        # Update the last API call start time
        self.last_call = time.monotonic()


if __name__ == "__main__":
    print("Rate limiter script called")
    limiter = RateLimiter(20)
    for i in range(5):
        limiter.wait()
        print(f"Call {i}")
