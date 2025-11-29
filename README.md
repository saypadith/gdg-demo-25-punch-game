# GDG DevFest Vientiane 2025 - Punch the Bug Demo 👊🐞

An interactive AI-powered game created for GDG DevFest Vientiane 2025. This demo showcases the power of **MediaPipe** for real-time hand gesture recognition and **Google Cloud BigQuery** for analytics.

## 🎮 How to Play

1.  **Launch the Game**: Run the Python script.
2.  **Make a Fist**: Raise your hand and form a **"Closed Fist"** ✊.
3.  **Punch the Target**: Move your fist over the floating target to "punch" it!
4.  **Score Points**: Each hit grants you 1 point and logs the event to the cloud.

## 🛠️ Technologies Used

-   **Python**: Core programming language.
-   **[MediaPipe](https://developers.google.com/mediapipe)**: On-device machine learning for hand gesture recognition.
-   **[OpenCV](https://opencv.org/)**: Computer vision library for video capture and rendering.
-   **[Google Cloud BigQuery](https://cloud.google.com/bigquery)**: Serverless data warehouse for storing game events.

## 🚀 Getting Started

### Prerequisites

-   Python 3.8 or higher
-   A webcam
-   Google Cloud credentials (for BigQuery logging)

### Installation

1.  **Install Dependencies**:
    ```bash
    pip install opencv-python mediapipe google-cloud-bigquery
    ```
2.  **Set up Credentials**:
    Ensure you have your Google Cloud service account key JSON file and set the environment variable:
    ```bash
    export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/service-account-key.json"
    ```

### Running the Demo

Run the game script:

```bash
python punch_game.py
```

Press `q` to quit the game.

## 📁 Project Structure

-   `punch_game.py`: Main game script. Handles video loop, AI inference, and BigQuery insertion.
-   `gesture_recognizer.task`: MediaPipe model file.
-   `target_sprite.png`: (Optional) Image for the target. Defaults to a circle if missing.

## 🤝 Contributing

Feel free to fork this project and add your own features, such as:
-   New gestures (Open Palm to shield?).
-   Different enemy types.
-   Power-ups!

## 📄 License

MIT
