from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(".")
OUTPUT_PATH = Path("docs/struktura_proekta_i_glavnye_faily.docx")
FONT_NAME = "Times New Roman"
FONT_SIZE = Pt(14)
TABLE_FONT_SIZE = Pt(9)


MAIN_FILES = {
    "README.md": "Главное пользовательское описание проекта: назначение, установка, команды скачивания данных, обучения, инференса и поиска островов.",
    "pyproject.toml": "Главный файл упаковки Python-проекта: зависимости, entry points CLI-команд, параметры setuptools и ruff.",
    "requirements.txt": "Минимальный список зависимостей для быстрого восстановления окружения.",
    "configs/pc_balanced.yaml": "Основной рабочий конфиг обученной версии Sentinel-2 + Sentinel-1 + DEM + ice_snow.",
    "src/geo_analiz/train.py": "Главная точка входа обучения: DataLoader, loss, optimizer, scheduler, валидация и checkpoint.",
    "src/geo_analiz/predict.py": "Главная точка входа инференса: загрузка checkpoint, тайловое предсказание, class/prob maps.",
    "src/geo_analiz/download_pc_patches.py": "Основной загрузчик bbox-патчей через Planetary Computer для Sentinel-2, Sentinel-1 и DEM.",
    "src/geo_analiz/filter_stack_manifests.py": "Фильтр чистых стеков и сборщик train/val/test CSV-манифестов.",
    "src/geo_analiz/detect_islands.py": "CLI-поиск кандидатов новых островов по ранней и поздней class map.",
    "src/geo_analiz/models/unet.py": "Реализация основной обученной модели U-Net.",
    "src/geo_analiz/data/dataset.py": "Dataset-классы для сегментации и change detection.",
    "src/geo_analiz/features/indices.py": "Расчет спектральных индексов и простая индексная классификация baseline.",
    "src/geo_analiz/postprocessing/islands.py": "Связные компоненты, водное кольцо и экспорт островных кандидатов.",
    "runs/pc_s1_ice_unet/best.pt": "Главный обученный checkpoint текущей нейросети.",
    "data/pc_s1_ice_combined/manifests/train.csv": "Главный train-манифест чистого объединенного датасета.",
    "data/pc_s1_ice_combined/manifests/val.csv": "Главный validation-манифест чистого объединенного датасета.",
    "data/pc_s1_ice_combined/manifests/test.csv": "Главный test-манифест чистого объединенного датасета.",
    "outputs/demo_result.png": "Главная визуализация результата сегментации.",
    "outputs/demo_island_result.png": "Главная демонстрация постобработки кандидата острова.",
}


SOURCE_DESCRIPTIONS = {
    "src/geo_analiz/config.py": "Загрузка YAML-конфигов и объединение словарей настроек.",
    "src/geo_analiz/losses.py": "Cross entropy, Dice loss и комбинированные loss-функции.",
    "src/geo_analiz/metrics.py": "Confusion matrix, IoU, F1, accuracy и метрики change detection.",
    "src/geo_analiz/baseline.py": "CLI для индексного baseline без нейросети.",
    "src/geo_analiz/prepare_manifests.py": "Сбор CSV-манифестов из папок patches/masks.",
    "src/geo_analiz/download_data.py": "Первый загрузчик публичных данных и генератор starter dataset.",
    "src/geo_analiz/models/blocks.py": "Базовые сверточные блоки для моделей.",
    "src/geo_analiz/models/factory.py": "Фабрика создания модели по конфигу.",
    "src/geo_analiz/models/siamese.py": "Siamese U-Net для двухдатного change detection.",
    "src/geo_analiz/io/raster.py": "Чтение и запись NPY/NPZ/GeoTIFF-массивов.",
    "src/geo_analiz/data/transforms.py": "Crop, padding, аугментации и нормализация каналов.",
}


def set_run_font(run, size: Pt = FONT_SIZE, name: str = FONT_NAME) -> None:
    run.font.name = name
    run.font.size = size
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = r_pr._add_rFonts()
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        r_fonts.set(qn(key), name)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    for style_name in ("Normal", "Heading 1", "Heading 2"):
        style = document.styles[style_name]
        style.font.name = FONT_NAME
        style.font.size = FONT_SIZE
        r_pr = style.element.get_or_add_rPr()
        r_fonts = r_pr.rFonts
        if r_fonts is None:
            r_fonts = r_pr._add_rFonts()
        for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            r_fonts.set(qn(key), FONT_NAME)


def add_heading(document: Document, text: str, level: int = 1) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(8 if level == 1 else 4)
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    run.bold = True
    set_run_font(run, size=Pt(16 if level == 1 else 14))


def add_text(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.first_line_indent = Cm(0.8)
    paragraph.paragraph_format.space_after = Pt(5)
    paragraph.paragraph_format.line_spacing = 1.08
    run = paragraph.add_run(text)
    set_run_font(run)


def add_code(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.left_indent = Cm(0.6)
    paragraph.paragraph_format.space_after = Pt(4)
    for index, line in enumerate(text.splitlines()):
        if index:
            paragraph.add_run().add_break()
        run = paragraph.add_run(line)
        set_run_font(run, size=Pt(10), name="Courier New")


def add_table(document: Document, headers: list[str], rows: list[list[str]], font_size: Pt = Pt(11)) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, size=font_size)


def format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size / 1024:.1f} KB"
    if size < 1024**3:
        return f"{size / 1024**2:.2f} MB"
    return f"{size / 1024**3:.2f} GB"


def file_category(path: Path) -> str:
    parts = path.parts
    suffix = path.suffix.lower()
    if "__pycache__" in parts or ".pytest_cache" in parts or suffix == ".pyc":
        return "служебный кэш"
    if path.as_posix() in MAIN_FILES:
        return "главный файл"
    if parts[0] == "src":
        return "исходный код"
    if parts[0] == "configs":
        return "конфигурация"
    if parts[0] == "tests":
        return "тест"
    if parts[0] == "scripts":
        return "генератор/служебный скрипт"
    if parts[0] == "docs":
        return "документ"
    if parts[0] == "outputs":
        return "выходной результат"
    if parts[0] == "runs":
        return "результат обучения"
    if parts[0] == "data":
        if "manifests" in parts:
            return "CSV-манифест"
        if "patches" in parts:
            return "патч данных"
        if "masks" in parts:
            return "маска классов"
        if "raw" in parts:
            return "сырой raster"
        return "данные"
    if suffix in {".md", ".toml", ".txt"}:
        return "корневой служебный файл"
    return "прочее"


def describe_file(path: Path) -> str:
    rel = path.as_posix()
    if rel in MAIN_FILES:
        return MAIN_FILES[rel]
    if rel in SOURCE_DESCRIPTIONS:
        return SOURCE_DESCRIPTIONS[rel]
    parts = path.parts
    suffix = path.suffix.lower()
    if "__pycache__" in parts or suffix == ".pyc":
        return "Автоматически созданный Python-кэш; не является исходным кодом проекта."
    if suffix == ".npy":
        if "patches" in parts:
            return "Массив спутникового патча в формате CHW."
        if "masks" in parts:
            return "Массив маски классов для соответствующего патча."
        if parts[0] in {"outputs", "runs"}:
            return "Сохраненный массив предсказания, вероятностей или демонстрационного результата."
        return "NumPy-массив данных проекта."
    if suffix in {".tif", ".tiff"}:
        return "GeoTIFF/raster-файл исходных спутниковых или DEM-данных."
    if suffix == ".csv":
        return "CSV-манифест или табличный файл со ссылками на данные."
    if suffix == ".jsonl":
        return "Построчный JSON с метаданными загрузки или историей обучения."
    if suffix == ".pt":
        return "PyTorch checkpoint с весами модели и состоянием обучения."
    if suffix == ".png":
        return "PNG-визуализация результата."
    if suffix == ".geojson":
        return "GeoJSON-слой с кандидатами островов."
    if suffix == ".yaml":
        return "YAML-конфиг эксперимента."
    if suffix == ".docx":
        return "Word-документ с отчетом или описанием проекта."
    if suffix == ".py":
        return "Python-модуль или скрипт проекта."
    return "Файл проекта."


def collect_files() -> list[Path]:
    ignored_dirs = {".git"}
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in ignored_dirs for part in path.parts):
            continue
        files.append(path)
    return sorted(files, key=lambda p: p.as_posix().lower())


def top_level_stats(files: list[Path]) -> list[list[str]]:
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for file in files:
        top = file.parts[0] if len(file.parts) > 1 else "."
        stats[top][0] += 1
        stats[top][1] += file.stat().st_size
    return [[top, str(count), format_size(size)] for top, (count, size) in sorted(stats.items())]


def category_stats(files: list[Path]) -> list[list[str]]:
    counter: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    for file in files:
        category = file_category(file)
        counter[category] += 1
        sizes[category] += file.stat().st_size
    return [[name, str(counter[name]), format_size(sizes[name])] for name in sorted(counter)]


def add_main_files_section(document: Document) -> None:
    add_heading(document, "3. Главные файлы проекта", level=1)
    add_text(
        document,
        "Главными я считаю файлы, без которых нельзя воспроизвести ключевой сценарий: собрать "
        "данные, обучить модель, запустить инференс и получить кандидатов островов. Ниже указаны "
        "основные точки управления проектом и смысл каждого файла.",
    )
    rows = []
    for path, description in MAIN_FILES.items():
        marker = "да"
        real_path = Path(path)
        size = format_size(real_path.stat().st_size) if real_path.exists() else "нет файла"
        rows.append([path, marker, size, description])
    add_table(document, ["Файл", "Главный", "Размер", "Назначение"], rows, font_size=Pt(9))


def add_tree_section(document: Document, files: list[Path]) -> None:
    add_heading(document, "1. Общая структура проекта", level=1)
    add_text(
        document,
        "Проект Geo Analiz организован как Python-пакет для спутниковой сегментации и поиска "
        "кандидатов новых островов. В корне лежат файлы установки и документации, в src находится "
        "исходный код, в configs - параметры экспериментов, в data - датасеты, в runs - результаты "
        "обучения, в outputs - демонстрационные предсказания, а в docs - сформированные отчеты.",
    )
    add_table(document, ["Верхний уровень", "Файлов", "Объем"], top_level_stats(files), font_size=Pt(10))
    add_text(
        document,
        "Смысловое разделение важно для магистерской работы: код, данные, результаты и отчеты не "
        "смешиваются. Это делает проект воспроизводимым и упрощает проверку каждого этапа."
    )
    add_code(
        document,
        "geo_analiz/\n"
        "  README.md, pyproject.toml, requirements.txt\n"
        "  src/geo_analiz/        # исходный код пакета\n"
        "  configs/               # YAML-конфиги экспериментов\n"
        "  data/                  # патчи, маски, манифесты и raw raster\n"
        "  runs/                  # checkpoint-файлы и history.jsonl\n"
        "  outputs/               # визуализации, class maps, GeoJSON\n"
        "  tests/                 # pytest-тесты\n"
        "  scripts/               # генераторы документов\n"
        "  docs/                  # Word-документы",
    )


def add_folder_sections(document: Document) -> None:
    add_heading(document, "2. Назначение основных папок", level=1)
    rows = [
        ["src/geo_analiz", "Главный пакет с кодом нейросети, загрузчиков, метрик, инференса и постобработки."],
        ["src/geo_analiz/models", "Архитектуры U-Net и Siamese U-Net, общие блоки и фабрика моделей."],
        ["src/geo_analiz/data", "Dataset-классы, crop, padding, аугментации и нормализация."],
        ["src/geo_analiz/features", "Спектральные индексы и индексный baseline."],
        ["src/geo_analiz/io", "Чтение/запись NPY, NPZ и GeoTIFF."],
        ["src/geo_analiz/postprocessing", "Связные компоненты, водное кольцо, GeoJSON-кандидаты."],
        ["configs", "Конфиги default, smoke, downloaded, pc_balanced и change_detection."],
        ["data", "Рабочие данные: raw raster, патчи, маски, CSV-манифесты и metadata.jsonl."],
        ["runs", "Результаты обучения: best.pt, last.pt, epoch checkpoints, history.jsonl."],
        ["outputs", "Файлы демонстрационного инференса и визуализации."],
        ["tests", "Автоматические тесты для индексов и постобработки."],
        ["scripts", "Скрипты генерации DOCX-документов."],
        ["docs", "Сформированные документы по разработке и структуре проекта."],
    ]
    add_table(document, ["Папка", "Роль"], rows, font_size=Pt(10))


def add_pipeline_section(document: Document) -> None:
    add_heading(document, "4. Главный рабочий сценарий", level=1)
    add_text(
        document,
        "Главный сценарий проекта состоит из пяти этапов: загрузка/нарезка патчей, фильтрация "
        "чистых стеков, обучение U-Net, инференс и поиск кандидатов островов. Каждый этап имеет "
        "собственный CLI-модуль и файловый результат."
    )
    rows = [
        ["1", "download_pc_patches.py", "data/pc_s1_ice_extra", "Скачать Sentinel-2/Sentinel-1/DEM bbox-патчи."],
        ["2", "filter_stack_manifests.py", "data/pc_s1_ice_combined/manifests", "Собрать чистые train/val/test CSV."],
        ["3", "train.py", "runs/pc_s1_ice_unet/best.pt", "Обучить U-Net и сохранить checkpoint."],
        ["4", "predict.py", "outputs/demo_classes.npy, outputs/demo_probs.npy", "Получить class map и probability map."],
        ["5", "detect_islands.py", "outputs/demo_island_candidates.geojson", "Найти объектные кандидаты островов."],
    ]
    add_table(document, ["Этап", "Главный файл", "Результат", "Смысл"], rows, font_size=Pt(9))
    add_code(
        document,
        "python -m geo_analiz.train --config configs/pc_balanced.yaml "
        "--train-manifest data/pc_s1_ice_combined/manifests/train.csv "
        "--val-manifest data/pc_s1_ice_combined/manifests/val.csv "
        "--output-dir runs/pc_s1_ice_unet",
    )


def add_code_sections(document: Document) -> None:
    add_heading(document, "5. Подробное описание исходного кода", level=1)
    rows = []
    for path in sorted(Path("src").rglob("*.py"), key=lambda p: p.as_posix()):
        if "__pycache__" in path.parts:
            continue
        rel = path.as_posix()
        rows.append([rel, "да" if rel in MAIN_FILES else "нет", describe_file(path)])
    add_table(document, ["Файл", "Главный", "Описание"], rows, font_size=Pt(8))


def add_config_data_sections(document: Document) -> None:
    add_heading(document, "6. Конфиги, данные, результаты и документы", level=1)
    config_rows = [[p.as_posix(), describe_file(p)] for p in sorted(Path("configs").glob("*")) if p.is_file()]
    add_heading(document, "6.1 Конфигурации", level=2)
    add_table(document, ["Файл", "Назначение"], config_rows, font_size=Pt(9))
    add_heading(document, "6.2 Датасеты и манифесты", level=2)
    add_text(
        document,
        "Каталог data содержит как небольшие демонстрационные данные, так и реальные скачанные "
        "патчи. Главный чистый набор для обученной версии находится в data/pc_s1_ice_combined/manifests. "
        "Физические патчи лежат в data/pc_balanced, data/pc_s1_ice_extra и data/pc_s1_ice_probe."
    )
    rows = []
    for path in [
        Path("data/downloaded/manifests/train.csv"),
        Path("data/downloaded/manifests/val.csv"),
        Path("data/downloaded/manifests/test.csv"),
        Path("data/pc_s1_ice_combined/manifests/train.csv"),
        Path("data/pc_s1_ice_combined/manifests/val.csv"),
        Path("data/pc_s1_ice_combined/manifests/test.csv"),
        Path("data/pc_s1_ice_combined/manifests/all.csv"),
    ]:
        if path.exists():
            rows.append([path.as_posix(), format_size(path.stat().st_size), describe_file(path)])
    add_table(document, ["Файл", "Размер", "Описание"], rows, font_size=Pt(9))
    add_heading(document, "6.3 Результаты обучения и инференса", level=2)
    rows = []
    for path in [
        Path("runs/pc_s1_ice_unet/best.pt"),
        Path("runs/pc_s1_ice_unet/history.jsonl"),
        Path("outputs/demo_result.png"),
        Path("outputs/demo_island_result.png"),
        Path("outputs/demo_island_candidates.geojson"),
    ]:
        if path.exists():
            rows.append([path.as_posix(), format_size(path.stat().st_size), describe_file(path)])
    add_table(document, ["Файл", "Размер", "Описание"], rows, font_size=Pt(9))


def add_inventory_section(document: Document, files: list[Path]) -> None:
    add_heading(document, "7. Полный инвентарь текущих файлов", level=1)
    add_text(
        document,
        "В этом приложении перечислены все файлы, найденные в рабочей папке проекта на момент "
        "создания документа. Кэш-файлы Python и pytest включены в список как служебные файлы, "
        "но они не являются главными исходными файлами и могут быть пересозданы автоматически."
    )
    add_table(document, ["Категория", "Файлов", "Объем"], category_stats(files), font_size=Pt(9))

    rows: list[list[str]] = []
    for index, path in enumerate(files, start=1):
        rel = path.as_posix()
        rows.append(
            [
                str(index),
                rel,
                file_category(path),
                format_size(path.stat().st_size),
                "да" if rel in MAIN_FILES else "нет",
                describe_file(path),
            ]
        )
    add_table(
        document,
        ["N", "Путь", "Категория", "Размер", "Главный", "Комментарий"],
        rows,
        font_size=TABLE_FONT_SIZE,
    )


def make_inventory_section_landscape(document: Document) -> None:
    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    section = document.add_section()
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Cm(29.7)
    section.page_height = Cm(21.0)
    section.top_margin = Cm(1.5)
    section.bottom_margin = Cm(1.5)
    section.left_margin = Cm(1.2)
    section.right_margin = Cm(1.2)


def build_document(files: list[Path]) -> Document:
    document = Document()
    configure_document(document)
    add_heading(document, "Описание структуры проекта Geo Analiz", level=1)
    add_text(
        document,
        "Документ описывает структуру проекта, назначение всех основных каталогов, главные файлы "
        "и полный инвентарь текущих файлов. Он подготовлен для ориентации в кодовой базе и для "
        "включения в материалы по разработке нейросетевой системы."
    )
    add_text(
        document,
        f"Всего в рабочей папке обнаружено файлов: {len(files)}. Суммарный объем без каталога .git: "
        f"{format_size(sum(file.stat().st_size for file in files))}."
    )
    add_tree_section(document, files)
    add_folder_sections(document)
    add_main_files_section(document)
    add_pipeline_section(document)
    add_code_sections(document)
    add_config_data_sections(document)
    make_inventory_section_landscape(document)
    add_inventory_section(document, files)
    return document


def count_document_tables(path: Path) -> int:
    with ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    return xml.count("<w:tbl>")


def main() -> None:
    files = collect_files()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = build_document(files)
    document.save(OUTPUT_PATH)
    print(OUTPUT_PATH)
    print(f"files_documented={len(files)}")
    print(f"tables={count_document_tables(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
