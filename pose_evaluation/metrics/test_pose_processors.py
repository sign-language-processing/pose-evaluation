from pathlib import Path

import numpy as np
import pytest
from numpy import ma
from pose_format import Pose

from pose_evaluation.metrics.pose_processors import AddTOffsetsToZPoseProcessor, TrimMeaninglessFramesPoseProcessor


def test_trim_pose(real_refined_landmark_pose_file_paths: list[Path]):
    for pose_path in real_refined_landmark_pose_file_paths:
        if "needs-trim" in pose_path.name:
            pose = Pose.read(pose_path.read_bytes())

            original_frame_count = pose.body.data.shape[0]

            processor = TrimMeaninglessFramesPoseProcessor(start=True, end=True)

            processed_pose = processor.process_pose(pose)

            # not expecting it to edit the original
            assert pose.body.data.shape[0] == original_frame_count, (
                f"Original data changed! Frames before: {original_frame_count}. Now: {pose.body.data.shape[0]}"
            )

            # should have fewer frames
            assert processed_pose.body.data.shape[0] < pose.body.data.shape[0], (
                f"{pose_path}, {pose.body}, {processed_pose.body}"
            )


@pytest.mark.parametrize("speed", [0.1, 1.0, 4.0])
def test_add_t_offsets_to_z_uses_speed(speed: float, real_pose_files: list[Pose]):
    for pose in real_pose_files:
        original_data = pose.body.data.copy()
        processed = AddTOffsetsToZPoseProcessor(speed=speed).process_pose(pose)

        frame_idx = original_data.shape[0] - 1
        expected_offset = speed / pose.body.fps * frame_idx
        delta = (processed.body.data[frame_idx, :, :, 2] - original_data[frame_idx, :, :, 2]).compressed()
        assert np.allclose(delta, expected_offset), f"speed {speed}: expected {expected_offset}, got {delta[:3]}"


def test_add_t_offsets_to_z_does_not_modify_input(real_pose_files: list[Pose]):
    for pose in real_pose_files:
        original_data = pose.body.data.copy()
        AddTOffsetsToZPoseProcessor(speed=4.0).process_pose(pose)
        assert np.array_equal(ma.getdata(pose.body.data), ma.getdata(original_data))
