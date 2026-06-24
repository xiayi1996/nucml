"""Utilities to generate data/datasets."""
import os

import nucml.exfor.parsing as exfor_parsing
import nucml.exfor.csv_creator as csv_creator
import nucml.config as config

exfor_path = config.exfor_path


def generate_exfor_dataset(user_path, modes=["neutrons", "protons", "alphas", "deuterons", "gammas", "helions"]):
    """Generate all EXFOR datasets for neutron-, proton-, alpha-, deuterons-, gammas-, and helion-induce reactions.

    Beware, NucML configuration needs to be performed first. See nucml.configure. The `modes` argument can be modified
    for the function to generate only user-defined datasets.

    Args:
        user_path (str): path-like string where all information including the datasets will be stored.
        modes (list, optional): Type of projectile for which to generate the datasets.
            Defaults to ["neutrons", "protons", "alphas", "deuterons", "gammas", "helions"].

    Returns:
        None
    """
    user_abs_path = os.path.abspath(user_path)
    tmp_dir = os.path.join(user_abs_path, "EXFOR/tmp/")
    heavy_dir = os.path.join(user_abs_path, "EXFOR/CSV_Files/")

    # 每一种入射粒子 mode 都独立处理：原始 C4 文件按 mode 分目录存放，
    # 后续生成的临时文本、原始 CSV 和补全后的 ML-ready CSV 也按 mode
    # 分目录落盘。这样可以避免不同反应类型的数据在中间产物阶段互相污染。
    for mode in modes:
        tmp_dir = os.path.join(user_abs_path, "EXFOR/tmp/")
        heavy_dir = os.path.join(user_abs_path, "EXFOR/CSV_Files/")
        exfor_directory = os.path.join(user_abs_path, "EXFOR/C4_Files/{}".format(mode))

        # 数据生成顺序不能调整：
        # 1. get_all() 解析 C4 定宽数值区和文本元数据，写入中间文本；
        # 2. csv_creator() 将中间文本合并成 EXFOR 原始 CSV，并可拼接 AME 特征；
        # 3. impute_original_exfor() 限定 MF=3、补全缺失值，生成建模使用的 CSV。
        exfor_parsing.get_all(exfor_parsing.get_c4_names(exfor_directory), heavy_dir, tmp_dir, mode=mode)
        csv_creator.csv_creator(heavy_dir, tmp_dir, mode, append_ame=True)
        csv_creator.impute_original_exfor(heavy_dir, tmp_dir, mode)
