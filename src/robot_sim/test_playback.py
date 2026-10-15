from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from PIL import Image

parquet_path = "/root/ros_ws/src/robot_sim/demo_data/data/chunk-000/file-000.parquet"
fps = 25

df = pd.read_parquet(parquet_path)

episodes_to_play = [2]

df = df[df["episode_index"].isin(episodes_to_play)]

for _, row in df.iterrows():
    images = []

    for key in (
        "observation.workspace_image",
        "observation.end_effector_image",
    ):
        png_bytes = row[key]["bytes"]
        image = np.array(Image.open(BytesIO(png_bytes)).convert("RGB"))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        images.append(image)

    # Resize to equal heights for side-by-side display
    height = min(img.shape[0] for img in images)
    resized = [cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height)) for img in images]
    frame = np.hstack(resized)

    cv2.imshow("Episode playback (workspace | end effector)", frame)

    if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
