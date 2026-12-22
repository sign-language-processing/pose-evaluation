from pathlib import Path

import numpy as np
import pytest
from numpy import ma
from pose_format import Pose
from spoken_to_signed.gloss_to_pose.concatenate import active_signing_span

from pose_evaluation.metrics.pose_processors import TrimMeaninglessFramesPoseProcessor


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


@pytest.mark.parametrize("start,end", [(True, True), (True, False), (False, True), (False, False)])
def test_trim_pose_start_end(start: bool, end: bool, real_refined_landmark_pose_file_paths: list[Path]):
    needs_trim = [path for path in real_refined_landmark_pose_file_paths if "needs-trim" in path.name]
    assert needs_trim, "expected at least one needs-trim test file"

    for pose_path in needs_trim:
        pose = Pose.read(pose_path.read_bytes())
        frame_count = len(pose.body.data)
        first_frame, last_frame = active_signing_span(pose)
        expected_first = first_frame if start else 0
        expected_last = last_frame if end else frame_count

        processed = TrimMeaninglessFramesPoseProcessor(start=start, end=end).process_pose(pose)

        assert len(processed.body.data) == expected_last - expected_first
        assert np.array_equal(ma.getdata(processed.body.data), ma.getdata(pose.body.data[expected_first:expected_last]))
        assert np.array_equal(processed.body.confidence, pose.body.confidence[expected_first:expected_last])
