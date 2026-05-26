import random
import time
import requests

# The URL of your running FastAPI server
SERVER_URL = "http://127.0.0.1:8000/add_data"

print("Starting simulation... Press Ctrl+C to stop.")

try:
    while True:
        # 1. Simulate a new data value (e.g., a random sensor reading between 20 and 80)
        simulated_value = random.uniform(20, 80)

        # 2. Send the data to the FastAPI server via a POST request
        payload = {"value": simulated_value}
        try:
            response = requests.post(SERVER_URL, params=payload)

            if response.status_code == 200:
                print(f"Sent: {simulated_value:.2f} -> Server Response: {response.json()}")
            else:
                print(f"Failed to send data. Status code: {response.status_code}")

        except requests.exceptions.ConnectionError:
            print(
                "Error: Cannot connect to the server. Is app.py running?"
            )

        # 3. Wait for 0.5 seconds before sending the next sample
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nSimulation stopped.")