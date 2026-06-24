"""Parsing utilities for the EXFOR database."""
import os
from natsort import natsorted

from nucml import general_utilities
import nucml.config as config


ame_dir_path = config.ame_dir_path


def get_c4_names(c4_directory):
    """Search given directory for EXFOR-generated C4 files.  It returns a list of relative paths for each found file.

    Args:
        c4_directory (str): Path to the directory containing all .c4 files.

    Returns:
        list: Contains relative paths to each encountered .c4 file.

    Raises:
        FileNotFoundError: If no C4 files are found an error will be raised.
    """
    # EXFOR C4 文件名中常带数字编号，natsorted 可按自然数字顺序排序，
    # 让解析输出在不同平台上更稳定，便于后续按行合并元数据。
    names = natsorted(general_utilities.get_files_w_extension(c4_directory, ".c4"))
    if len(names) == 0:
        raise FileNotFoundError("No .C4 files found. Check your provided path.")
    return names


def _extract_basic_data_from_c4(c4_file, tmp_path, heavy_path):
    # 第一遍扫描 C4 文件：抽取数值截面数据以及单行元数据。
    # 数值区位于固定的 #---><----> 分隔线和 #/DATA 之间，直接追加到 heavy 文件；
    # 作者、年份、机构等标签写到 tmp 文件，等待 csv_creator 按数据点数展开。
    with open(c4_file) as infile, \
            open(os.path.join(heavy_path, "all_cross_sections.txt"), 'a') as num_data, \
            open(os.path.join(tmp_path, 'authors.txt'), 'a') as authors, \
            open(os.path.join(tmp_path, 'years.txt'), 'a') as years, \
            open(os.path.join(tmp_path, 'institutes.txt'), 'a') as institute, \
            open(os.path.join(tmp_path, 'entry.txt'), 'a') as entry, \
            open(os.path.join(tmp_path, 'refcode.txt'), 'a') as refcode, \
            open(os.path.join(tmp_path, 'dataset_num.txt'), 'a') as dataset_num, \
            open(os.path.join(tmp_path, 'dates.txt'), 'a') as date:
        tag_writers = {'#AUTHOR1': authors, '#YEAR': years, '#ENTRY': entry, '#REF-CODE': refcode}
        copy = False
        for line in infile:
            matched = [match for match in tag_writers.keys() if line.startswith(match)]
            if matched:
                copy = False
                tag_writers[matched[0]].write(line)
            elif line.startswith(r'#DATASET') and len(line) > 16:
                copy = False
                dataset_num.write(line)
            elif line.startswith(r"#INSTITUTE"):
                copy = False
                institute.write(line)
            elif line.startswith(r"#DATE"):
                copy = False
                date.write(line)
            elif line.startswith(r"#---><---->o<-><-->ooo<-------><-------><-------><-------><-------><-------><-------><-------><-><-----------------------><---><->o"):  # noqa
                # 该长分隔线是 C4 数值表头的结束标记；后续非标签行就是定宽数值记录。
                copy = True
            elif line.startswith(r"#/DATA"):
                copy = False
            elif copy:
                num_data.write(line)


def _write_complex_data(outfile, lines, idx, line):
    # TITLE、REFERENCE、REACTION 等字段可能被 EXFOR 拆成多行，并用 "#+"
    # 表示续行。这里把最多三段续行拼回一行，保证后续 DataFrame 对齐。
    detection_point = r"#+"
    if not lines[idx + 2].startswith(detection_point):
        outfile.write(line)
        return

    to_write = str(line.strip('\n')) + " " + str(lines[idx+2].strip('#+').strip())
    if lines[idx + 4].startswith(detection_point):
        to_write += " " + str(lines[idx+4].strip('#+').strip())
        if lines[idx + 6].startswith(detection_point):
            to_write += " " + str(lines[idx+6].strip('#+').strip())

    to_write += "\n"
    outfile.write(to_write)


def _extract_complex_data_from_c4(c4_file, tmp_path):
    # 第二遍扫描 C4 文件：处理可能跨行的标题、参考文献、反应式和数据点数量。
    # 这些字段不能像基本标签那样直接逐行复制，需要检测续行并拼接。
    with open(c4_file, "r") as infile, \
            open(os.path.join(tmp_path, 'titles.txt'), 'a') as titles, \
            open(os.path.join(tmp_path, 'references.txt'), 'a') as references, \
            open(os.path.join(tmp_path, 'data_points_per_experiment_refined.txt'), 'a') as data_points, \
            open(os.path.join(tmp_path, 'reaction_notations.txt'), 'a') as reactions:
        lines = infile.readlines()
        writers = {'#TITLE': titles, '#REFERENCE': references, '#DATA': data_points, '#REACTION': reactions}
        for idx, line in enumerate(lines):
            matched = [match for match in writers.keys() if line.startswith(match)]
            if matched:
                _write_complex_data(matched[0], lines, idx, line)
        reactions.write(line)


def get_all(c4_list, heavy_path, tmp_path, mode="neutrons"):
    """Retrieve all avaliable information from all .c4 files.

    This function combines the proccesses defined on:

    - get_c4_names()
    - get_raw_datapoints()
    - get_authors()
    - get_years()
    - get_institutes()
    - get_dates()
    - get_titles()
    - get_references()
    - get_reaction_notation()
    - get_datapoints_per_experiment()

    It is optimized to run faster than running the individual functions.

    Args:
        c4_list (list): List containing paths to all .c4 files.
        heavy_path (str): Path to directory where heavy files are to be saved.
        tmp_path (str): Path to directory where temporary files are to be saved.
        mode (str): The reaction projectile of the provided C4 files.

    Returns:
        None

    Raises:
        FileNotFoundError: If no .c4 files are in the provided list, then an error is raised.
    """
    if len(c4_list) == 0:
        raise FileNotFoundError("No .c4 files found.")

    # tmp_path 保存轻量文本元数据，heavy_path 保存大体量截面数据。
    # reset=True 确保同一 mode 重跑时不会把旧解析结果追加进新结果。
    tmp_path = os.path.join(tmp_path, "Extracted_Text_" + mode + "/")
    heavy_path = os.path.join(heavy_path, "EXFOR_" + mode + "/")
    general_utilities.initialize_directories([tmp_path, heavy_path], reset=True)

    cross_section_file = os.path.join(heavy_path, "all_cross_sections.txt")
    general_utilities.remove_file(cross_section_file)

    for c4_file in c4_list:
        _extract_basic_data_from_c4(c4_file, tmp_path, heavy_path)

    # 标题、参考文献和反应式等复杂字段单独处理，避免在第一遍数值扫描中
    # 混入多行续写逻辑，降低 C4 解析出错时的定位难度。
    for c4_file in c4_list:
        _extract_complex_data_from_c4(c4_file, tmp_path)

    # C4 数值区是定宽格式。这里按 EXFOR C4 列边界插入分隔符，转成
    # pandas 更容易读取的分号分隔文本。
    output_path = os.path.join(heavy_path, "all_cross_sections_v1.txt")
    indexex = [5, 11, 12, 15, 19, 20, 21, 22, 31, 40, 49, 58, 67, 76, 85, 94, 97, 122, 127, 130]
    general_utilities._write_file_with_separators(cross_section_file, output_path, indexex, ";")
    os.remove(cross_section_file)
