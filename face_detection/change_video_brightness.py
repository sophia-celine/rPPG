import argparse
from pathlib import Path

import cv2


def preview_video_adjustments(input_path, initial_brightness=0, initial_contrast=1.0):
    """Open a GUI with the first frame and wait for brightness/contrast selection."""
    if initial_brightness < -100 or initial_brightness > 100:
        raise ValueError("O brilho deve estar entre -100 e 100")
    if initial_contrast < 0.5 or initial_contrast > 3.0:
        raise ValueError("O contraste deve estar entre 0.5 e 3.0")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {input_path}")

    success, first_frame = capture.read()
    capture.release()
    if not success:
        raise RuntimeError(f"Não foi possível ler o primeiro frame: {input_path}")

    max_preview_width = 1280
    max_preview_height = 720
    height, width = first_frame.shape[:2]
    scale = min(max_preview_width / width, max_preview_height / height, 1.0)
    preview_width = int(width * scale)
    preview_height = int(height * scale)
    first_frame = cv2.resize(
        first_frame,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA,
    )

    window_name = "Ajustar vídeo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, preview_width, preview_height + 130)

    brightness_state = {"value": initial_brightness + 100}
    contrast_state = {"value": int(initial_contrast * 100)}
    accepted = {"value": False}

    def update_preview(_=None):
        brightness = brightness_state["value"] - 100
        contrast = contrast_state["value"] / 100.0
        adjusted = cv2.convertScaleAbs(
            first_frame,
            alpha=contrast,
            beta=brightness,
        )

        canvas = cv2.copyMakeBorder(
            adjusted,
            0,
            130,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(35, 35, 35),
        )

        button_width = 230
        button_height = 42
        button_x = (canvas.shape[1] - button_width) // 2
        button_y = preview_height + 75
        cv2.rectangle(
            canvas,
            (button_x, button_y),
            (button_x + button_width, button_y + button_height),
            (80, 160, 80),
            -1,
        )
        cv2.putText(
            canvas,
            "Editar video",
            (button_x + 49, button_y + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, canvas)

    def on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        button_width = 230
        button_height = 42
        button_x = (preview_width - button_width) // 2
        button_y = preview_height + 75
        if (
            button_x <= x <= button_x + button_width
            and button_y <= y <= button_y + button_height
        ):
            accepted["value"] = True

    def update_brightness(value):
        brightness_state["value"] = value
        update_preview()

    def update_contrast(value):
        contrast_state["value"] = max(value, 50)
        update_preview()

    cv2.createTrackbar(
        "Brilho (-100 a 100)",
        window_name,
        brightness_state["value"],
        200,
        update_brightness,
    )
    cv2.createTrackbar(
        "Contraste (0.5 a 3.0)",
        window_name,
        contrast_state["value"],
        300,
        update_contrast,
    )
    cv2.setMouseCallback(window_name, on_mouse)
    update_preview()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if accepted["value"]:
            cv2.destroyWindow(window_name)
            cv2.waitKey(1)
            break
        if key in (27, ord("q")):
            cv2.destroyWindow(window_name)
            cv2.waitKey(1)
            return None

    return (
        brightness_state["value"] - 100,
        contrast_state["value"] / 100.0,
    )


def change_video_brightness(
    input_path,
    output_path=None,
    brightness=0,
    contrast=1.0,
):
    """Apply brightness and contrast to every frame and save an AVI I420 copy."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Vídeo de entrada não encontrado: {input_path}")

    if output_path is None:
        output_path = input_path.with_name(
            f"{input_path.stem}_brightened.avi"
        )
    else:
        output_path = Path(output_path)

    if output_path.suffix.lower() != ".avi":
        raise ValueError("O caminho de saída deve ter a extensão .avi")
    if output_path.resolve() == input_path.resolve():
        raise ValueError("O caminho de saída deve ser diferente do vídeo de entrada")
    if brightness < -100 or brightness > 100:
        raise ValueError("O brilho deve estar entre -100 e 100")
    if contrast < 0.5 or contrast > 3.0:
        raise ValueError("O contraste deve estar entre 0.5 e 3.0")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Propriedades inválidas no vídeo: {input_path}")
    if width % 2 or height % 2:
        capture.release()
        raise ValueError(
            "O codec I420 exige largura e altura pares; "
            f"vídeo recebido: {width}x{height}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"I420")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Não foi possível criar o vídeo de saída I420: {output_path}"
        )

    frame_count = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            adjusted_frame = cv2.convertScaleAbs(
                frame,
                alpha=contrast,
                beta=brightness,
            )
            writer.write(adjusted_frame)
            frame_count += 1
            print(frame_count, end="\r", flush=True)
    finally:
        capture.release()
        writer.release()

    if frame_count == 0:
        raise RuntimeError(f"Nenhum frame foi lido do vídeo: {input_path}")

    print(f"\nVídeo editado salvo em: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mostra o primeiro frame para ajustar brilho e contraste."
    )
    parser.add_argument("video_path", help="Caminho do vídeo de entrada")
    parser.add_argument(
        "--brightness",
        type=int,
        default=0,
        help="Brilho inicial: de -100 a 100 (padrão: 0)",
    )
    parser.add_argument(
        "--contrast",
        type=float,
        default=1.0,
        help="Contraste inicial: de 0.5 a 3.0 (padrão: 1.0)",
    )
    args = parser.parse_args()

    selected = preview_video_adjustments(
        args.video_path,
        initial_brightness=args.brightness,
        initial_contrast=args.contrast,
    )
    if selected is not None:
        brightness, contrast = selected
        change_video_brightness(
            args.video_path,
            brightness=brightness,
            contrast=contrast,
        )
