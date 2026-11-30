"""Detect faces in a brightened AVI and anonymize the corresponding original AVI."""

import argparse
import math
from pathlib import Path

import cv2
import h5py
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    from .face_back_tracking import find_first_face_and_backtrack
    from .process_video_optimized import (
        FACE_MODEL_PATH,
        FACE_MODEL_URL,
        IDS_CSV_PATH,
        MOVEMENT_INTERVAL_FRAMES,
        MOVEMENT_THRESHOLD_EYE_DISTANCE_FACTOR,
        _append_process_blur_regions,
        _create_process_blur_regions_group,
        anonymize_frame,
        download_model,
        eye_distance_pixels,
        get_face_blur_indices,
        load_standardized_ids,
    )
except ImportError:
    from face_back_tracking import find_first_face_and_backtrack
    from process_video_optimized import (
        FACE_MODEL_PATH,
        FACE_MODEL_URL,
        IDS_CSV_PATH,
        MOVEMENT_INTERVAL_FRAMES,
        MOVEMENT_THRESHOLD_EYE_DISTANCE_FACTOR,
        _append_process_blur_regions,
        _create_process_blur_regions_group,
        anonymize_frame,
        download_model,
        eye_distance_pixels,
        get_face_blur_indices,
        load_standardized_ids,
    )


def infer_original_video(brightened_path):
    """Infer ``nome_brightened.avi`` as ``nome.avi``."""
    brightened_path = Path(brightened_path)
    suffix = "_brightened"
    if brightened_path.suffix.lower() != ".avi":
        raise ValueError("O vídeo modificado deve ser um arquivo AVI")
    if not brightened_path.stem.endswith(suffix):
        raise FileNotFoundError(
            "Não foi possível inferir o original; use --original porque o "
            "arquivo modificado não termina com '_brightened.avi'."
        )

    original_path = brightened_path.with_name(
        f"{brightened_path.stem[:-len(suffix)]}{brightened_path.suffix}"
    )
    if not original_path.is_file():
        raise FileNotFoundError(f"Vídeo original não encontrado: {original_path}")
    return original_path


def resolve_output_video(original_path, standardized_id, ids_csv_path):
    if standardized_id:
        return original_path.with_name(f"{standardized_id}{original_path.suffix}")

    standardized_ids = load_standardized_ids(ids_csv_path)
    patient_id = original_path.parent.name.replace(".", "_")
    standardized_id = standardized_ids.get(patient_id)
    if standardized_id is None:
        raise ValueError(
            f"A pasta do vídeo '{original_path.parent.name}' não foi "
            f"encontrada na planilha de IDs: {ids_csv_path}"
        )
    return original_path.with_name(f"{standardized_id}{original_path.suffix}")


def process_video_from_brightened(
    brightened_path,
    original_path=None,
    output_path=None,
    standardized_id=None,
    ids_csv_path=IDS_CSV_PATH,
    show=False,
):
    """Detect landmarks in the brightened video and apply them to the original."""
    brightened_path = Path(brightened_path)
    if not brightened_path.is_file():
        raise FileNotFoundError(
            f"Vídeo modificado não encontrado: {brightened_path}"
        )

    original_path = (
        infer_original_video(brightened_path)
        if original_path is None
        else Path(original_path)
    )
    if not original_path.is_file():
        raise FileNotFoundError(
            f"Vídeo original não encontrado: {original_path}"
        )

    if output_path is None:
        output_video_path = resolve_output_video(
            original_path,
            standardized_id,
            ids_csv_path,
        )
    else:
        output_video_path = Path(output_path)
        if output_video_path.suffix.lower() != ".avi":
            raise ValueError("O vídeo de saída deve ter extensão .avi")

    for input_path in (brightened_path, original_path):
        if output_video_path.resolve() == input_path.resolve():
            raise ValueError(
                "O vídeo anonimizado não pode sobrescrever os vídeos de entrada"
            )

    download_model(FACE_MODEL_URL, FACE_MODEL_PATH)

    face_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    blur_indices = get_face_blur_indices()

    brightened_capture = cv2.VideoCapture(str(brightened_path))
    original_capture = cv2.VideoCapture(str(original_path))
    if not brightened_capture.isOpened():
        raise RuntimeError(
            f"Não foi possível abrir o vídeo modificado: {brightened_path}"
        )
    if not original_capture.isOpened():
        brightened_capture.release()
        raise RuntimeError(
            f"Não foi possível abrir o vídeo original: {original_path}"
        )

    brightened_width = int(brightened_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    brightened_height = int(brightened_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    original_width = int(original_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(original_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(brightened_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = brightened_capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = original_capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    if (brightened_width, brightened_height) != (
        original_width,
        original_height,
    ):
        brightened_capture.release()
        original_capture.release()
        raise ValueError(
            "Os vídeos original e modificado devem ter o mesmo tamanho"
        )
    if original_width % 2 or original_height % 2:
        brightened_capture.release()
        original_capture.release()
        raise ValueError(
            "O codec I420 exige largura e altura pares; "
            f"vídeo recebido: {original_width}x{original_height}"
        )

    output_landmarks_path = output_video_path.with_name(
        f"{output_video_path.stem}_landmarks.h5"
    )
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    video_writer = cv2.VideoWriter(
        str(output_video_path),
        cv2.VideoWriter_fourcc(*"I420"),
        fps,
        (original_width, original_height),
    )
    if not video_writer.isOpened():
        brightened_capture.release()
        original_capture.release()
        raise RuntimeError(
            f"Não foi possível criar o vídeo anonimizado: {output_video_path}"
        )

    landmarks_file = h5py.File(output_landmarks_path, "w")
    blur_regions_group = landmarks_file.create_group("blur_regions")
    blur_regions_group.attrs["schema_version"] = 1
    blur_regions_group.attrs["coordinate_system"] = (
        "Zero-based video pixel coordinates (x, y), origin at top left"
    )
    blur_regions_group.attrs["frame_indexing"] = (
        "Zero-based frame indices; start_frame and end_frame are inclusive"
    )
    blur_regions_group.attrs["description"] = (
        "Manual blur polygons and standard per-frame face blur polygons."
    )
    blur_regions_group.attrs["frame_width"] = original_width
    blur_regions_group.attrs["frame_height"] = original_height
    process_blur_regions_group = _create_process_blur_regions_group(
        blur_regions_group,
        group_name="face_blur",
    )

    landmarks_file.attrs["video_filename"] = output_video_path.name
    landmarks_file.attrs["frame_width"] = original_width
    landmarks_file.attrs["frame_height"] = original_height
    landmarks_file.attrs["fps"] = fps
    landmarks_file.attrs["coordinate_system"] = (
        "MediaPipe normalized face coordinates"
    )
    landmarks_file.attrs["coordinate_order"] = "x, y, z"
    landmarks_file.attrs["z_definition"] = (
        "Relative depth estimate; not a physical distance."
    )
    landmarks_file.attrs["landmark_count"] = 478
    landmarks_file.attrs["frame_indexing"] = (
        "Zero-based; dataset row i matches video frame i"
    )
    landmarks_file.attrs["detection_source"] = str(brightened_path)
    landmarks_file.attrs["anonymization_source"] = str(original_path)

    chunk_frames = max(1, min(total_frames or 64, 64))
    landmark_datasets = {
        "landmarks": landmarks_file.create_dataset(
            "landmarks",
            shape=(total_frames, 478, 3),
            maxshape=(None, 478, 3),
            dtype=np.float32,
            chunks=(chunk_frames, 478, 3),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        ),
        "face_detected": landmarks_file.create_dataset(
            "face_detected",
            shape=(total_frames,),
            maxshape=(None,),
            dtype=np.bool_,
            chunks=(chunk_frames,),
            compression="gzip",
            compression_opts=4,
        ),
        "source_frame": landmarks_file.create_dataset(
            "source_frame",
            shape=(total_frames,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(chunk_frames,),
            compression="gzip",
            compression_opts=4,
        ),
    }
    landmark_datasets["landmarks"].attrs["description"] = (
        "Normalized x, y, z coordinates for the first face in each "
        "brightened-video frame. Values are carried forward when detection fails."
    )
    landmark_datasets["face_detected"].attrs["description"] = (
        "True when this frame has a new detection; False when landmarks "
        "were reused."
    )
    landmark_datasets["source_frame"].attrs["description"] = (
        "Zero-based frame index where the landmarks in this row "
        "were last detected."
    )

    frame_number = 0
    last_result = None
    last_landmarks_source_frame = -1
    process_blur_regions_buffer = []
    frames_with_face = 0
    frames_without_face = 0
    previous_landmarks = None
    previous_measurement_frame = None
    movement_index = 0.0

    try:
        with vision.FaceLandmarker.create_from_options(
            face_options
        ) as face_landmarker:
            first_face_result, first_face_index = (
                find_first_face_and_backtrack(
                    brightened_capture,
                    face_landmarker,
                    fps,
                    face_options=face_options,
                )
            )
            if first_face_result is None:
                raise RuntimeError(
                    "Nenhum rosto foi detectado no vídeo modificado"
                )

            last_result = first_face_result
            last_landmarks_source_frame = first_face_index

            while True:
                original_success, original_frame = original_capture.read()
                brightened_success, brightened_frame = (
                    brightened_capture.read()
                )
                if not original_success or not brightened_success:
                    break

                timestamp_ms = int(frame_number * 1000 / fps)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(brightened_frame, cv2.COLOR_BGR2RGB),
                )
                face_result = face_landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                is_backtracked_frame = (
                    not face_result.face_landmarks
                    and frame_number < first_face_index
                )
                blur_result = (
                    first_face_result
                    if is_backtracked_frame
                    else (
                        face_result
                        if face_result.face_landmarks
                        else last_result
                    )
                )
                if face_result.face_landmarks:
                    last_result = face_result
                    last_landmarks_source_frame = frame_number

                if blur_result is None or not blur_result.face_landmarks:
                    raise RuntimeError(
                        f"Nenhum landmark disponível para o frame {frame_number}"
                    )

                frame_landmarks = np.asarray(
                    [
                        [landmark.x, landmark.y, landmark.z]
                        for landmark in blur_result.face_landmarks[0]
                    ],
                    dtype=np.float32,
                )
                if frame_landmarks.shape != (478, 3):
                    raise ValueError(
                        "Esperados 478 landmarks com x, y, z; "
                        f"recebido {frame_landmarks.shape} no frame "
                        f"{frame_number}"
                    )

                if frame_number >= landmark_datasets["landmarks"].shape[0]:
                    new_capacity = max(
                        frame_number + 1,
                        landmark_datasets["landmarks"].shape[0] * 2,
                        1,
                    )
                    for dataset in landmark_datasets.values():
                        dataset.resize(new_capacity, axis=0)

                landmark_datasets["landmarks"][frame_number] = frame_landmarks
                landmark_datasets["face_detected"][frame_number] = bool(
                    face_result.face_landmarks
                )
                landmark_datasets["source_frame"][frame_number] = (
                    last_landmarks_source_frame
                )

                frame_blur_regions = []
                anonymized_frame = anonymize_frame(
                    original_frame,
                    blur_result.face_landmarks,
                    blur_indices,
                    frame_blur_regions,
                )
                process_blur_regions_buffer.extend(
                    (
                        frame_number,
                        name,
                        polygon,
                        role,
                        stroke_width,
                    )
                    for name, role, polygon, stroke_width in frame_blur_regions
                )
                if frame_number % 128 == 127:
                    _append_process_blur_regions(
                        process_blur_regions_group,
                        process_blur_regions_buffer,
                    )
                    process_blur_regions_buffer.clear()

                video_writer.write(anonymized_frame)

                if face_result.face_landmarks:
                    frames_with_face += 1
                    current_landmarks = face_result.face_landmarks[0]
                    if previous_landmarks is None:
                        previous_landmarks = current_landmarks
                        previous_measurement_frame = frame_number
                    elif (
                        frame_number - previous_measurement_frame
                        >= MOVEMENT_INTERVAL_FRAMES
                    ):
                        if len(previous_landmarks) == len(current_landmarks):
                            threshold_pixels = (
                                MOVEMENT_THRESHOLD_EYE_DISTANCE_FACTOR
                                * eye_distance_pixels(
                                    current_landmarks,
                                    original_width,
                                    original_height,
                                )
                            )
                            distances = [
                                math.hypot(
                                    (current.x - previous.x) * original_width,
                                    (current.y - previous.y) * original_height,
                                )
                                for previous, current in zip(
                                    previous_landmarks,
                                    current_landmarks,
                                )
                            ]
                            moved = [
                                distance
                                for distance in distances
                                if distance > threshold_pixels
                            ]
                            if distances:
                                moved_fraction = len(moved) / len(distances)
                                average_moved = (
                                    sum(moved) / len(moved) if moved else 0.0
                                )
                                reference_units = (
                                    average_moved / threshold_pixels
                                    if threshold_pixels > 0
                                    else 0.0
                                )
                                movement_index += (
                                    moved_fraction * reference_units
                                )
                        previous_landmarks = current_landmarks
                        previous_measurement_frame = frame_number
                else:
                    frames_without_face += 1

                frame_number += 1
                print(
                    f"\r{frame_number}/{total_frames if total_frames > 0 else '?'} "
                    "frames processados",
                    end="",
                    flush=True,
                )

                if show:
                    cv2.imshow("Vídeo anonimizado", anonymized_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
    finally:
        brightened_capture.release()
        original_capture.release()
        video_writer.release()
        _append_process_blur_regions(
            process_blur_regions_group,
            process_blur_regions_buffer,
        )
        for dataset in landmark_datasets.values():
            dataset.resize(frame_number, axis=0)
        landmarks_file.attrs["frame_count"] = frame_number
        landmarks_file.close()
        if show:
            cv2.destroyAllWindows()

    total_processed = frames_with_face + frames_without_face
    detection_rate = (
        frames_with_face / total_processed if total_processed else 0.0
    )
    print()
    print(f"Frames com rosto: {frames_with_face}")
    print(f"Frames sem rosto: {frames_without_face}")
    print(f"Taxa de detecção: {detection_rate:.4f}")
    print(f"Índice de movimento: {movement_index:.2f}")
    print(f"Vídeo anonimizado salvo em: {output_video_path}")
    print(f"Landmarks salvos em: {output_landmarks_path}")

    return {
        "output_video": output_video_path,
        "landmarks_h5": output_landmarks_path,
        "movement_index": movement_index,
        "detection_rate": detection_rate,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Detecta landmarks no vídeo modificado e anonimiza o original."
        )
    )
    parser.add_argument(
        "brightened_video",
        help="Caminho do vídeo AVI modificado",
    )
    parser.add_argument(
        "--original",
        help="Caminho do vídeo original; opcional com nome _brightened.avi",
    )
    parser.add_argument("--output", help="Caminho do vídeo anonimizado")
    parser.add_argument(
        "--standardized-id",
        help="ID usado no nome do vídeo de saída",
    )
    parser.add_argument(
        "--ids-csv",
        default=str(IDS_CSV_PATH),
        help="Planilha CSV de IDs",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe o vídeo durante o processamento",
    )
    args = parser.parse_args()

    process_video_from_brightened(
        args.brightened_video,
        original_path=args.original,
        output_path=args.output,
        standardized_id=args.standardized_id,
        ids_csv_path=args.ids_csv,
        show=args.show,
    )


if __name__ == "__main__":
    main()
