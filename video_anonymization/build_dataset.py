
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path


dataset_raw_path = r"A:\dataset_raw"
dataset_path = r"A:\dataset"


def normalize_id(value):
    return str(value).strip().replace(".", "_")


def load_id_mapping(ids_path):
    ids_path = Path(ids_path)
    if not ids_path.is_file():
        raise FileNotFoundError(f"Planilha de IDs não encontrada: {ids_path}")

    with ids_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        required_columns = {"Data Id", "Id do paciente"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "A planilha de IDs precisa conter as colunas "
                "'Data Id' e 'Id do paciente'."
            )

        mapping = {}
        for row_number, row in enumerate(reader, start=2):
            anonymized_id = (row["Data Id"] or "").strip()
            patient_id = normalize_id(row["Id do paciente"] or "")
            if not anonymized_id or not patient_id:
                raise ValueError(
                    f"ID vazio na linha {row_number} da planilha: {ids_path}"
                )
            if patient_id in mapping:
                raise ValueError(
                    f"ID de paciente duplicado na planilha: {patient_id}"
                )
            mapping[patient_id] = anonymized_id

    return mapping


def load_filename_relations(relations_path):
    relations_path = Path(relations_path)
    if not relations_path.is_file():
        raise FileNotFoundError(
            f"Planilha de relação de arquivos não encontrada: {relations_path}"
        )

    relations = []
    with relations_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        required_columns = {"original_name", "copy_name"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "A planilha de relação precisa conter as colunas "
                "'original_name' e 'copy_name'."
            )

        for row_number, row in enumerate(reader, start=2):
            original_name = (row["original_name"] or "").strip()
            copy_name = (row["copy_name"] or "").strip()
            if not original_name or not copy_name:
                raise ValueError(
                    f"Nome vazio na linha {row_number} da planilha: "
                    f"{relations_path}"
                )
            relations.append((original_name, copy_name))

    # More specific names must be checked before generic ecg_{date}.csv.
    relations.sort(key=lambda relation: len(relation[0]), reverse=True)
    return relations


def filename_matches(template, filename):
    template = template.lower()
    filename = filename.lower()
    pattern = re.escape(template).replace(r"\{date\}", ".+")
    return re.fullmatch(pattern, filename, flags=re.DOTALL) is not None


def build_copy_name(template, anonymized_id):
    copy_name = template
    for placeholder in ("{anonimizedId}", "{anonymizedId}", "anonimizedId", "anonymizedId"):
        copy_name = copy_name.replace(placeholder, anonymized_id)
    return copy_name


def move_anonymized_video(source_folder, destination_folder, anonymized_id):
    expected_name = f"{anonymized_id}.avi"

    for candidate in source_folder.iterdir():
        if (
            candidate.is_file()
            and candidate.suffix.lower() == ".avi"
            and candidate.stem.lower() == anonymized_id.lower()
        ):
            destination = destination_folder / expected_name
            if destination.exists():
                destination.unlink()
            shutil.move(str(candidate), str(destination))
            return True

    print(
        f"AVISO: paciente/pasta '{source_folder.name}' não possui o vídeo "
        f"AVI '{expected_name}'."
    )
    return False


def build_dataset(raw_path, destination_path, ids_path, relations_path):
    raw_path = Path(raw_path)
    destination_path = Path(destination_path)

    if not raw_path.is_dir():
        raise FileNotFoundError(f"Caminho do dataset bruto não encontrado: {raw_path}")

    id_mapping = load_id_mapping(ids_path)
    relations = load_filename_relations(relations_path)
    destination_path.mkdir(parents=True, exist_ok=True)

    for source_folder in sorted(raw_path.iterdir(), key=lambda path: path.name):
        if not source_folder.is_dir():
            continue

        source_id = normalize_id(source_folder.name)
        anonymized_id = id_mapping.get(source_id)
        if anonymized_id is None:
            print(
                f"AVISO: pasta '{source_folder.name}' não está definida na "
                f"planilha de IDs '{ids_path}'."
            )
            continue

        destination_folder = destination_path / anonymized_id
        destination_folder.mkdir(parents=True, exist_ok=True)

        for source_file in sorted(source_folder.iterdir(), key=lambda path: path.name):
            if not source_file.is_file():
                continue

            if source_file.suffix.lower() == ".h5":
                shutil.copy2(
                    str(source_file),
                    str(destination_folder / source_file.name),
                )
                continue

            if source_file.suffix.lower() != ".csv":
                continue

            matched = False
            for original_name, copy_name in relations:
                if filename_matches(original_name, source_file.name):
                    output_name = build_copy_name(copy_name, anonymized_id)
                    destination = destination_folder / output_name
                    shutil.copy2(str(source_file), str(destination))
                    matched = True
                    break

            if not matched:
                print(
                    f"AVISO: CSV '{source_file.name}' da pasta "
                    f"'{source_folder.name}' não está definido na planilha "
                    f"'{relations_path}'."
                )

        move_anonymized_video(source_folder, destination_folder, anonymized_id)


def main():
    script_folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Constrói o dataset anonimizado a partir dos dados brutos."
    )
    parser.add_argument("--dataset_raw_path", default=dataset_raw_path)
    parser.add_argument("--dataset_path", default=dataset_path)
    parser.add_argument(
        "--ids",
        default=r"C:\Users\Sophia\Documents\rPPG_data\dataset\ids.csv",
    )
    parser.add_argument(
        "--relations",
        default=str(script_folder / "filenames_relation.csv"),
    )
    args = parser.parse_args()

    try:
        build_dataset(args.dataset_raw_path, args.dataset_path, args.ids, args.relations)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERRO: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())