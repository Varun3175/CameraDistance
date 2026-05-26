import random
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 1. Initialize data containers with a maximum length of 50
max_samples = 50
x_data = deque(maxlen=max_samples)
y_data = deque(maxlen=max_samples)

# Initialize a counter for the X-axis (time/samples)
current_x = 0

# 2. Set up the plot
fig, ax = plt.subplots()
(line,) = ax.plot([], [], lw=2, color="blue")  # Returns a line object

# Style the plot
ax.set_title("Real-Time Data Simulation (Recent 50 Samples)")
ax.set_xlabel("Time / Samples")
ax.set_ylabel("Value")
ax.grid(True)


# 3. Define the initialization function (sets up the background)
def init():
    line.set_data([], [])
    return (line,)


# 4. Define the animation function (called every 0.5 seconds)
def update(frame):
    global current_x

    # Simulate receiving a new data point
    new_y = random.uniform(10, 100)  # Replace this with your actual data source

    # Append new data (oldest data automatically drops off if length > 50)
    x_data.append(current_x)
    y_data.append(new_y)

    current_x += 1

    # Update the line data
    line.set_data(x_data, y_data)

    # Dynamically adjust the X and Y axes limits to fit the rolling data
    ax.set_xlim(min(x_data), max(x_data) + 1 if len(x_data) > 1 else 1)
    ax.set_ylim(
        min(y_data) - 5, max(y_data) + 5 if len(y_data) > 1 else 105
    )  # Padds the Y-axis slightly

    return (line,)


# 5. Create the animation
# interval=500 means 500 milliseconds (0.5 seconds)
ani = FuncAnimation(
    fig, update, init_func=init, interval=500, cache_frame_data=False
)

# Display the plot
plt.show()