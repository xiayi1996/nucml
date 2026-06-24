"""Hosts main function needed to generate a CSV file from the parsed EXFOR C4 files."""
import os
import logging
import numbers
import numpy as np
import pandas as pd
from functools import partial

import nucml.objects.objects as objects
import nucml.config as config

ame_dir_path = config.ame_dir_path


def _read_additional_features(tmp_path):
    ws_csv_reader = partial(pd.read_csv, delim_whitespace=True, header=None)
    py_reader = partial(pd.read_csv, header=None, engine="python")

    # 这些文本文件由 parsing.get_all() 生成。不同字段的分隔方式不完全相同，
    # 因此根据 EXFOR 标签格式分别使用空白分隔或 python engine 自定义分隔符。
    df1 = ws_csv_reader(os.path.join(tmp_path, "reaction_notations.txt"), names=["Reaction", "Reaction_Notation"])
    df2 = py_reader(os.path.join(tmp_path, "titles.txt"), sep="#TITLE      ", names=["Keyword", "Title"])
    df3 = ws_csv_reader(os.path.join(tmp_path, "data_points_per_experiment_refined.txt"), names=["Data", "Multiple"])
    df4 = ws_csv_reader(os.path.join(tmp_path, "years.txt"), names=["Keyword", "Year"])
    df5 = py_reader(os.path.join(tmp_path, "authors.txt"), sep="    ", names=["Keyword", "Author"])
    df6 = py_reader(os.path.join(tmp_path, "institutes.txt"), sep="  ", names=["Keyword", "Institute"])
    df7 = ws_csv_reader(os.path.join(tmp_path, "dates.txt"), names=["Keyword", "Date"])
    df8 = py_reader(os.path.join(tmp_path, "references.txt"), sep="#REFERENCE  ", names=["Keyword", "Reference"])
    df9 = py_reader(os.path.join(tmp_path, "dataset_num.txt"), sep="#DATASET    ", names=["Keyword", "Dataset_Number"])
    df10 = py_reader(os.path.join(tmp_path, "entry.txt"), sep="#ENTRY      ", names=["Keyword", "EXFOR_Entry"])
    df11 = py_reader(os.path.join(tmp_path, "refcode.txt"), sep="#REF-CODE   ", names=["Keyword", "Reference_Code"])

    # EXFOR 的标题、作者、年份等元数据通常是一组实验一行；数值截面数据则是一组实验多行。
    # Multiple 记录了每组实验包含的数据点数，所以需要按 Multiple 重复元数据行，
    # 使其和 all_cross_sections_v1.txt 中的每个数值数据点一一对齐。
    logging.info("EXFOR CSV: Expanding information based on the number of datapoints per experimental campaign...")
    pre_final = pd.concat([df3, df1, df2, df4, df5, df6, df7, df8, df9, df10, df11], axis=1)
    final = pre_final.reindex(pre_final.index.repeat(pre_final.Multiple))
    final['position'] = final.groupby(level=0).cumcount() + 1

    # Indexing only required information and saving file
    final = final[[
        "Reaction_Notation", "Title", "Year", "Author", "Institute", "Date", "Reference",
        "Dataset_Number", "EXFOR_Entry", "Reference_Code"]]
    final = final.reset_index(drop=True)

    return final


def _merge_additional_features(df, tmp_path):
    final = _read_additional_features(tmp_path)

    # 将展开后的元数据列写回主截面 DataFrame。缺失的文本字段使用可读默认值，
    # 后续用户筛查数据时可以区分“真实为空”和“解析未找到”。
    fillna_defaults = {
        'Title': "No Title Found. Check EXFOR.",
        'Reference': "No Reference Found. Check EXFOR.",
        'Short_Reference': "No Reference Found. Check EXFOR.",
        'Author': "No Author Found. Check EXFOR.",
        'EXFOR_Pointer': "No Pointer"
    }
    for name in [
            'Reaction_Notation', 'Title', 'Year', 'Author', 'Institute', 'Date', 'Reference', 'Dataset_Number',
            'EXFOR_Entry', 'Reference_Code']:
        df[name] = final[name].fillna(fillna_defaults[name])

    df.EXFOR_Pointer = df.EXFOR_Pointer.apply(lambda x: str(int(x)) if isinstance(x, numbers.Number) else x)
    df.Date = df.Date.apply(lambda x: str(x)[:4] + "/" + str(x)[4:6] + "/" + str(x)[6:])
    df.Institute = df.Institute.apply(lambda x: x.replace("(", "").replace(")", ""))

    return df


def _format_projectiles(df):
    # C4 中 projectile 使用整数编码；这里转成可读名称，并同时生成 Z/A/N，
    # 便于多 projectile 模型直接使用入射粒子的核组成作为特征。
    df = df.replace({
        'Projectile': {1: "neutron", 1001: "proton", 2003: "helion", 0: "gamma", 1002: "deuteron", 2004: "alpha"}})

    if df.Projectile.unique()[0] == "neutron":
        Projectile_Z, Projectile_A, Projectile_N = 0, 1, 1
    elif df.Projectile.unique()[0] == "proton":
        Projectile_Z, Projectile_A, Projectile_N = 1, 1, 0
    elif df.Projectile.unique()[0] == "helion":
        Projectile_Z, Projectile_A, Projectile_N = 2, 3, 1
    elif df.Projectile.unique()[0] == "gamma":
        Projectile_Z, Projectile_A, Projectile_N = 0, 0, 0
    elif df.Projectile.unique()[0] == "deuteron":
        Projectile_Z, Projectile_A, Projectile_N = 1, 2, 1
    elif df.Projectile.unique()[0] == "alpha":
        Projectile_Z, Projectile_A, Projectile_N = 2, 4, 2
    df["Projectile_Z"] = Projectile_Z
    df["Projectile_A"] = Projectile_A
    df["Projectile_N"] = Projectile_N
    return df


def _append_ame(df_workxs):
    # AME_Natural_Properties_w_NaN 提供核素质量、结合能、分离能等核结构特征。
    # EXFOR 和 AME 的列名不完全一致，先重命名为统一的 N/Z/A/Element_Flag 后再合并。
    masses = pd.read_csv(os.path.join(ame_dir_path, "AME_Natural_Properties_w_NaN.csv")).rename(
        columns={'N': 'Neutrons', 'A': 'Mass_Number', 'Neutrons': 'N', 'Mass_Number': 'A', 'Flag': 'Element_Flag'})
    df_workxs = df_workxs.reset_index(drop=True)
    masses = masses.reset_index(drop=True)
    df = df_workxs.merge(masses, on=['N', 'Z'], how='left')
    df = df.drop(columns=["A_x", "A_y", "N", "EL"]).rename(columns={'Neutrons': 'N', 'Mass_Number': 'A'})
    df = df[~df['N'].isnull()]
    df[["N", "A"]] = df[["N", "A"]].astype(int)
    df["O"].fillna(value="Other", inplace=True)
    return df


def _calculate_energy_data_elv_uncertainty(df):
    # 原始 C4 常给出绝对不确定度。先转换为相对不确定度，后续可按 MT、机构、
    # 同位素等分组求均值，用来补齐缺失的不确定度。
    df["Uncertainty_E"] = df["dEnergy"]/df["Energy"]
    df["Uncertainty_D"] = df["dData"]/df["Data"]
    df["Uncertainty_ELV"] = df["dELV/HL"]/df["ELV/HL"]
    return df


def _reorder_imputed_dataframe(df):
    # 输出列顺序按“EXFOR 原始信息 -> 派生 projectile 特征 -> AME/核数据特征”组织，
    # 方便人读 CSV，也方便 load_exfor_ml_ready() 识别前段连续特征。
    new_order = list(df.columns)[:35]
    new_order_2 = list(df.columns)[-6:]
    new_order.extend(new_order_2)
    nuclear_data_target = list(df.columns)[35:-6]
    new_order.extend(nuclear_data_target)

    df = df[new_order]
    return df


def impute_original_exfor(heavy_path, tmp_path, mode, append_ame=True, MF_number="3"):
    """Impute missing values in the CSV files created using the csv_creator() function.

    It generates a new CSV files with filled missing values. The main features with considerable
    missing values are the Uncertainties in both Energy and Cross Section. It also limits the
    dataset to a particular type (MF ENDF code).

    - EXFOR_mode_MF3_AME_no_RawNaN: is a dataset created for personal use. It contains no
        missing values in both the EXFOR and the AME data entries. Furthermore, it is limited to
        reaction data rows (MF=3).

    Args:
        heavy_path (str): Path to directory where heavy files generated by the csv_creator() function are stored.
            This directory will also be used to store the resulting CSV files.
        tmp_path (str): Path to directory where temporary files are to be saved.
        mode (str): The reaction projectile of the originally provided C4 files.
        append_ame (bool): If True, the AME data will be appended to the final EXFOR CSV files. It is recommended this
            is always set to True. The features can be afterwards eliminated if wanted. Defaults to True.
        MF_number (str, optional): The MT ENDF code of data to retrieve and impute. Defaults to "3".

    Returns:
        None
    """
    heavy_path = os.path.join(heavy_path, "EXFOR_{}".format(mode))
    tmp_path = os.path.join(tmp_path, "Extracted_Text_{}".format(mode))
    csv_name = os.path.join(heavy_path, "EXFOR_{}_ORIGINAL.csv".format(mode))
    df = pd.read_csv(csv_name)

    if append_ame:
        # 先拼接 AME，再过滤 MF=3；这样丢弃行之前能保留所有可匹配核素的结构特征。
        df = _append_ame(df)

    # MF=3 表示反应截面数据，是 NucML 监督学习管线的主要目标。
    # Cos/LO 与 dCos/LO 不是该建模任务的核心字段，因此在这里移除。
    df[['MF', 'MT']] = df[['MF', 'MT']].astype(str)
    df = df[df["MF"] == MF_number].drop(columns=["MF", "Cos/LO", "dCos/LO"])

    df = _calculate_energy_data_elv_uncertainty(df)

    # 不确定度按多个粒度逐步补齐：先按 MT、机构、同位素分组使用组均值，
    # 再用 I78 对激发能/半衰期相关不确定度做补齐。
    for uncertainty_col in ['Uncertainty_E', 'Uncertainty_D', 'Uncertainty_ELV']:
        for interpolation_col in ['MT', 'Institute', 'Isotope']:
            df[uncertainty_col] = df[[interpolation_col, uncertainty_col]].groupby(
                interpolation_col).transform(lambda x: x.fillna(x.mean()))

    df["Uncertainty_ELV"] = df[["I78", "Uncertainty_ELV"]].groupby("I78").transform(lambda x: x.fillna(x.mean()))

    df.dEnergy = df.dEnergy.fillna(df.Energy * df.Uncertainty_E)
    df.dData = df.dData.fillna(df.Data * df.Uncertainty_D)
    df["dELV/HL"] = df["dELV/HL"].fillna(df["ELV/HL"] * df["Uncertainty_ELV"])

    df.Uncertainty_D = df.Uncertainty_D.replace(to_replace=np.inf, value=0)
    df.dData = df.dData.replace(to_replace=np.nan, value=0)
    df[["dELV/HL", 'ELV']] = df[["dELV/HL", 'ELV']].replace(to_replace=np.nan, value=0)

    # 其余缺失值用 0 兜底，随后添加几何半径相关特征。
    # 半径采用经验公式 R = 1.25 * A^(1/3)，中子/核半径比作为附加尺度特征。
    df.fillna(value=0, inplace=True)

    df["Nucleus_Radius"] = 1.25 * np.power(df["A"], 1/3)
    df["Neutron_Nucleus_Radius_Ratio"] = 0.8 / df["Nucleus_Radius"]

    df = _reorder_imputed_dataframe(df)
    df = df.drop(columns=["Uncertainty_D", "Uncertainty_E", "Uncertainty_ELV"])
    df = df[~df.Reaction_Notation.str.contains("RAW")]
    df = df[~(df.Data < 0)]
    df.to_csv(os.path.join(heavy_path, "EXFOR_" + mode + "_MF3_AME_no_RawNaN.csv"), index=False)


def _parse_neutrons_protons_mass_number(df):
    # Target_ZA 是紧凑的 ZZAAA 编码；先补齐到 5 位，再拆出 Z 和 A。
    df['Target_ZA'] = df['Target_ZA'].astype(str)

    # 保证每一行都有相同字符长度，避免氢、氦等轻核素解析错位。
    max_length = 5
    df.Target_ZA = df.Target_ZA.apply(lambda x: '0'*(max_length - len(x)) + x)

    df['Z'] = df['Target_ZA'].str[0:2].astype(int).fillna(0)
    df['A'] = df['Target_ZA'].str[2:5].astype(int).fillna(0)

    # 中子数由质量数减质子数得到，是后续 AME 合并和特征工程的关键键。
    df['N'] = df['A'] - df["Z"]
    return df


def _parse_and_format_numerical_columns(df):
    # EXFOR C4 数值字段是定宽科学计数法，常省略 "E" 标记。
    # 先按字符串清理，再在指数符号前补上 "E"，最后统一转 float。
    cols = ["Energy", "dEnergy", "Data", "dData", "Cos/LO", "dCos/LO", "ELV/HL", "dELV/HL"]
    df[cols] = df[cols].astype(str)
    df[cols] = df[cols].replace(to_replace="         ", value=np.nan)

    # 去掉引号和首尾空白，空字符串视为缺失值。
    for col in cols:
        df[col] = df[col].str.strip("\"").strip()

    df[cols] = df[cols].replace(to_replace="", value=np.nan)

    # C4 数值字段固定 9 个字符；左侧补空格后才能可靠检查第 6/7 位的指数符号。
    max_length = 9

    for col in cols:
        df[col] = df[col].apply(lambda x: x if pd.isnull(x) else ' '*(max_length - len(x)) + x)

    # Python 无法直接识别 "1.234+5" 这类 C4 表达，需转成 "1.234E+5"。
    for col in cols:
        new_col = []
        values = df[col].values
        for x in values:
            if pd.isnull(x):
                new_col.append(x)
            elif "+" == x[7] or "-" == x[7]:
                y = x[0:7]
                z = x[7:]
                new_col.append(y + "E" + z)
            elif "+" == x[6] or "-" == x[6]:
                y = x[0:6]
                z = x[6:]
                new_col.append(y + "E" + z)
            else:
                new_col.append(x)
        df[col] = new_col

    # 完成格式修复后再转 float，保留 NaN 供后续插值/填补逻辑处理。
    for col in cols:
        df[col] = df[col].astype(float)

    df.EXFOR_SubAccession_Number = df.EXFOR_SubAccession_Number.astype(int)
    return df


def _make_metadata_exfor_status_readable(df):
    # 将 EXFOR 的紧凑状态码转成可读标签；这些标签后续既可用于筛选，
    # 也可作为 one-hot 分类特征进入模型。
    metastate_dict = {
        " ": "All_or_Total", "G": "Ground", "1": "M1", "2": "M2", "3": "M3", "4": "M4", "5": "M5", "?": "Unknown",
        "+": "More_than_1", "T": "All_or_Total"}
    exfor_status_dict = {
        "U": "Un_normalized", "A": "Approved_by_Author", "C": "Correlated", "D": "Dependent", "O": "Outdated",
        "P": "Preliminary", "R": "Re_normalized", "S": "Superseded", " ": "Other"}
    df = df.replace({
        "Target_Metastable_State": metastate_dict, "Product_Metastable_State": metastate_dict,
        "EXFOR_Status": exfor_status_dict, "Center_of_Mass_Flag": {"C": "Center_of_Mass", " ": "Lab"}})
    return df


def csv_creator(heavy_path, tmp_path, mode, append_ame=True):
    """Create various CSV files from the information extracted using the get_all() function.

    This function is usually called after the get_all() function. The following CSV files will be created:

    - EXFOR_mode_ORIGINAL.csv: Contains the EXFOR database in it's original state.
    - EXFOR_mode_ORIGINAL_w_AME.csv: Contains the same features as in the original CSV
        file plus AME data appended to each row. The appended AME is the original data therefore
        not containing natural element data.

    Note: mode refers to the type of projectile selected in the 'mode' argument.

    Args:
        heavy_path (str): Path to directory where heavy files generated by the get_all() function are stored. This
            directory will also be used to store the resulting CSV files.
        tmp_path (str): Path to directory where temporary files are to be saved.
        mode (str): The reaction projectile of the originally provided C4 files.
        append_ame (bool): If True, the AME data will be appended to the final EXFOR CSV files. It is recommended this
            is always set to True. The features can be afterwards eliminated if wanted. Defaults to True.

    Returns:
        None
    """
    heavy_path = os.path.join(heavy_path, "EXFOR_{}".format(mode))
    tmp_path = os.path.join(tmp_path, "Extracted_Text_{}".format(mode))

    colnames = [
        "Projectile", "Target_ZA", "Target_Metastable_State", "MF", "MT", "Product_Metastable_State",
        "EXFOR_Status", "Center_of_Mass_Flag", "Energy", "dEnergy", "Data", "dData", "Cos/LO", "dCos/LO",
        "ELV/HL", "dELV/HL", "I78", "Short_Reference", "EXFOR_Accession_Number", "EXFOR_SubAccession_Number",
        "EXFOR_Pointer"]
    df = pd.read_csv(
        os.path.join(heavy_path, "all_cross_sections_v1.txt"), names=colnames, header=None, index_col=False, sep=";")

    # 主数值表先完成核素编码、数值格式和状态码清理，再与实验元数据和 AME 表合并。
    df = _parse_neutrons_protons_mass_number(df)
    df = _parse_and_format_numerical_columns(df)
    df = _make_metadata_exfor_status_readable(df)

    cat_cols = ["Target_Metastable_State", "MF", "MT", "I78", "Product_Metastable_State", "Center_of_Mass_Flag"]

    # 类别列保留字符串形式，并去除 C4 定宽字段带来的空白。
    for col in cat_cols:
        df[col] = df[col].astype(str)
        df[col] = df[col].str.strip("\"").strip()

    # I78 描述 ELV/HL 列的物理含义，把缩写展开成更容易理解的类别名。
    df = df.replace({"I78": {
        "E2": "Secondary_Energy", "LVL": "Level", "HL": "Half_Life", "DLV": "Level_Range",
        "EXC": "Excitation", "DE2": "Secondary_Energy_Range", "MIN": "Minimum_Energy",
        "MAX": "Maximum_Energy", "": "Other"}})

    df.drop(columns=['Target_ZA'], inplace=True)

    df = _merge_additional_features(df, tmp_path)
    df = _format_projectiles(df)

    element_w_a = objects.load_zan()
    element_w_a = pd.DataFrame.from_dict(element_w_a, orient='index')
    # EXFOR 中存在 heavy water 这类非普通核素条目，手动补充映射以保证 merge 不丢行。
    element_w_a.loc['12019'] = ['Heavy Water', 19, 1, 20, "Heavy Water"]

    df = df.merge(element_w_a, on=['N', 'Z', 'A'], how='left')

    df[["EXFOR_Accession_Number", "Dataset_Number", "EXFOR_Entry"]] = df[[
        "EXFOR_Accession_Number", "Dataset_Number", "EXFOR_Entry"]].astype(str)
    csv_name = os.path.join(heavy_path, "EXFOR_" + mode + "_ORIGINAL.csv")
    df.to_csv(csv_name, index=False)

    if append_ame:
        df = _append_ame(df)
        csv_name = os.path.join(heavy_path, "EXFOR_" + mode + "_ORIGINAL_w_AME.csv")
        df.to_csv(csv_name, index=False)
