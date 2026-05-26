import io
from collections import deque
import matplotlib
import matplotlib.pyplot as plt
from fastapi import FastAPI, Response

# Force Matplotlib to use a non-interactive backend (Crucial for servers/APIs)
matplotlib.use("Agg")

app = FastAPI()

# 1. Thread-safe data containers for the recent 50 samples
MAX_SAMPLES = 50
x_data = deque(maxlen=MAX_SAMPLES)
y_data = deque(maxlen=MAX_SAMPLES)
current_x = 0


@app.post("/add_data")
async def add_data(value: float):
    """Endpoint for Kotlin to send new data points.

    Example: POST http://your-server-ip:8000/add_data?value=42.5
    """
    global current_x

    # Append new data (automatically drops oldest if > 50)
    x_data.append(current_x)
    y_data.append(value)
    current_x += 1

    return {"status": "success", "current_samples": len(x_data)}


@app.get("/get_graph")
async def get_graph():
    """Endpoint for Kotlin to fetch the updated real-time graph.

    Returns a raw PNG image stream.
    """
    # If no data has been received yet, handle gracefully
    if not x_data:
        return {"error": "No data available yet"}

    # 2. Create the plot dynamically
    # we create and destroy the figure each time to prevent memory leaks
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(list(x_data), list(y_data), lw=2, color="#007ACC", marker="o")
    ax.set_ylim(-12, 12)

    # Styling the graph for mobile viewing
    ax.set_title("Real-Time Data Stream (Recent 50 Samples)", fontsize=12)
    ax.set_xlabel("Time / Sequence", fontsize=10)
    ax.set_ylabel("Value", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)

    # Tight layout ensures labels aren't cut off on mobile screens
    plt.tight_layout()

    # 3. Save the plot to an in-memory buffer instead of saving to a file
    img_buf = io.BytesIO()
    plt.savefig(img_buf, format="png", dpi=150)
    img_buf.seek(0)

    # Close the plot to free up server RAM
    plt.close(fig)

    # 4. Return the raw bytes as a PNG image response
    return Response(content=img_buf.getvalue(), media_type="image/png")

@app.get("/get_data")
async def get_data():
    """Optional endpoint to fetch the current data points as JSON.

    Useful for debugging or if you want to plot on the client side instead.
    """
    return {"x": list(x_data), "y": list(y_data)}

if __name__ == "__main__":
    import uvicorn

    # The string MUST be "filename:app_variable_name"
    # Since your file is graphs.py and your FastAPI instance is app = FastAPI()
    uvicorn.run("graphs:app", host="0.0.0.0", port=8000, reload=True)