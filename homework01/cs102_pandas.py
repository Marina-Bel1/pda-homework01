import pandas as pd
import re
from typing import Tuple


# Задача 1
def filter_fsuir_students(data: pd.DataFrame) -> Tuple[int, int, pd.DataFrame]:
    """
    Создает подвыборку студентов факультета систем управления и робототехники (ФСУиР).
    Возвращает количество таких студентов, количество уникальных групп и отфильтрованный датасет.
    """
    fsuir = data[data["факультет"] == "факультет систем управления и робототехники"].copy()
    num_students = len(fsuir)
    num_groups = fsuir["группа"].nunique()
    return num_students, num_groups, fsuir


# Задача 2
def find_homonymous_students(df: pd.DataFrame) -> Tuple[bool, int, pd.Series, str]:
    homonyms = df[df.duplicated("surname", keep=False)]
    total_homonyms = len(homonyms)
    has_homonyms = total_homonyms > 0

    course_homonyms = df[df.duplicated(["surname", "курс"], keep=False)]
    homonyms_per_course = course_homonyms["курс"].value_counts().sort_index()

    max_homonym_group = homonyms["группа"].value_counts().idxmax()
    return has_homonyms, total_homonyms, homonyms_per_course, max_homonym_group

# Задача 3
def gender_identification(patronym: str) -> str:
    """
    Определяет пол по отчеству. Возвращает пол: female/male/unknown.
    """
    if pd.isna(patronym) or not isinstance(patronym, str) or not patronym.strip():
        return "unknown"

    patronym_lower = patronym.lower().strip()

    male_endings = ("ович", "евич", "ич")
    female_endings = ("овна", "евна", "ична", "инична")

    if patronym_lower.endswith(male_endings):
        return "male"
    elif patronym_lower.endswith(female_endings):
        return "female"
    else:
        return "unknown"


def analyze_patronyms(df: pd.DataFrame) -> Tuple[int, pd.Series]:
    """
    Определяет количество студентов без отчества и распределение студентов по полу на основе отчества.
    """
    patronym_col = "patronim"
    students_without_patronym = int(df[patronym_col].fillna("").astype(str).str.strip().eq("").sum())

    genders = df[patronym_col].apply(gender_identification)
    gender_counts = genders.value_counts()

    return students_without_patronym, gender_counts


# Задача 4
def faculty_statistics(data: pd.DataFrame) -> Tuple[pd.DataFrame, Tuple[str, int], Tuple[str, int]]:
    """
    Подсчитывает количество студентов на каждом факультете,
    а также определяет факультеты с максимальным и минимальным числом студентов.
    """
    faculty_col = "факультет"

    counts_series = data[faculty_col].value_counts()
    faculty_counts_df = counts_series.reset_index()
    faculty_counts_df.columns = ["Факультет", "Количество студентов"]

    max_faculty = (counts_series.idxmax(), int(counts_series.max()))
    min_faculty = (counts_series.idxmin(), int(counts_series.min()))

    return faculty_counts_df, max_faculty, min_faculty


# Задача 5
def course_statistics(data: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Вычисляет среднее и медианное число студентов на каждом курсе (по факультетам).
    Возвращает две серии с результатами: сначала средние, потом медиана.
    """
    course_col = "курс"
    faculty_col = "факультет"

    faculty_course_sizes = data.groupby([course_col, faculty_col]).size().reset_index(name="count")

    mean_students = faculty_course_sizes.groupby(course_col)["count"].mean().round(1)
    median_students = faculty_course_sizes.groupby(course_col)["count"].median().round(1)

    return mean_students, median_students


# Задача 6
def most_popular_name(data: pd.DataFrame) -> Tuple[str, str, str, str, float]:
    """
    Определяет самое популярное имя, группу с наибольшим количеством студентов с этим именем,
    факультет, курс и долю таких студентов в общем числе.
    """
    name_col = "name"
    group_col = "группа"
    faculty_col = "факультет"
    course_col = "курс"

    popular_name = data[name_col].value_counts().idxmax()
    students_with_popular_name = data[data[name_col] == popular_name]
    name_group = students_with_popular_name[group_col].value_counts().idxmax()

    group_info = data[data[group_col] == name_group].iloc[0]
    faculty = group_info[faculty_col]
    course = group_info[course_col]

    name_ratio = round(len(students_with_popular_name) / len(data), 2)

    return popular_name, name_group, faculty, course, name_ratio


# Задача 7
def find_students_with_name_starting_P(data: pd.DataFrame) -> pd.DataFrame:
    """
    Находит студентов, чье имя встречается ровно один раз и начинается на "П".
    Выводит их ФИО, факультет и курс.
    """
    name_counts = data["name"].value_counts()
    unique_names = name_counts[name_counts == 1].index

    mask = data["name"].isin(unique_names) & data["name"].str.startswith(("П", "п"), na=False)
    result_df = data.loc[mask, ["фио", "факультет", "курс"]]

    return result_df


# Задача 8
def highest_avg_grade_faculty(data: pd.DataFrame) -> Tuple[str, str, int]:
    """
    Находит факультет, на котором средний балл студентов третьего курса самый высокий.
    Определяет пол, средний балл которого выше.
    """
    course_col = "курс"
    faculty_col = "факультет"
    grade_col = "средний_балл"
    patronym_col = "patronim"

    third_course = data[course_col].astype(str).str.startswith("3")
    data_3rd_course = data[third_course].copy()

    faculty_avg_grades = data_3rd_course.groupby(faculty_col)[grade_col].mean()
    best_faculty = faculty_avg_grades.idxmax()

    best_fac_students = data_3rd_course[data_3rd_course[faculty_col] == best_faculty].copy()
    best_fac_students["gender"] = best_fac_students[patronym_col].apply(gender_identification)

    valid_students = best_fac_students[best_fac_students["gender"].isin(["male", "female"])]
    gender_avg_grades = valid_students.groupby("gender")[grade_col].mean()

    best_gender = gender_avg_grades.idxmax()
    best_grade_rounded = int(round(gender_avg_grades.max()))

    return best_faculty, best_gender, best_grade_rounded


# Задача 9
def find_consecutive_students(data: pd.DataFrame) -> pd.DataFrame:
    """
    Находит первых 5 студентов, которым номера были присвоены подряд.
    Выводит их ИСУ, ФИО, факультет, курс и номер группы.
    """
    isu_col = "ису"
    output_cols = [isu_col, "фио", "факультет", "курс", "группа"]

    df_sorted = data.sort_values(by=isu_col).reset_index(drop=True)

    for i in range(len(df_sorted) - 4):
        window = df_sorted.iloc[i : i + 5]
        isu_values = window[isu_col].tolist()

        if isu_values[4] - isu_values[0] == 4 and len(set(isu_values)) == 5:
            return window[output_cols]

    return pd.DataFrame(columns=output_cols)


if __name__ == "__main__":
    data = pd.read_csv("isu_fake_data.csv")
    data["surname"] = data["фио"].apply(lambda x: x.split()[0])
    data["name"] = data["фио"].apply(lambda x: x.split()[1])
    data["patronim"] = data["фио"].apply(lambda x: x.split()[2] if len(x.split()) > 2 else "")

    # Задача 1
    num_students, num_groups, fsuir = filter_fsuir_students(data)
    print(f"Студентов на ФСУиР: {num_students}, Групп: {num_groups}")

    # Задача 2
    has_homonyms, total_homonyms, homonyms_per_course, max_homonym_group = find_homonymous_students(fsuir)
    print(f"Есть однофамильцы: {has_homonyms}, Всего: {total_homonyms}, Группа с максимумом: {max_homonym_group}")
    print(f"На каждом курсе:\n{homonyms_per_course}")

    # Задача 3
    students_without_patronym, gender_counts = analyze_patronyms(fsuir)
    print(f"Студентов без отчества: {students_without_patronym}")
    print("Распределение по полу:\n", gender_counts)

    # Задача 4
    faculty_counts, max_faculty, min_faculty = faculty_statistics(data)
    print(f"Факультет с наибольшим числом студентов: {max_faculty}")
    print(f"Факультет с наименьшим числом студентов: {min_faculty}")

    # Задача 5
    mean_students, median_students = course_statistics(data)
    print("Среднее число студентов на курсах:\n", mean_students)
    print("Медианное число студентов на курсах:\n", median_students)

    # Задача 6
    popular_name, name_group, faculty, course, name_ratio = most_popular_name(data)
    print(f"Самое популярное имя: {popular_name}, Группа: {name_group}, Факультет: {faculty}, Курс: {course}")
    print(f"Доля студентов с этим именем: {name_ratio}")

    # Задача 7
    result_7 = find_students_with_name_starting_P(data)
    print("Студенты с именем, начинающимся на П и встречающимся ровно один раз:")
    print(result_7)

    # Задача 8
    fac, best_gender, best_grade = highest_avg_grade_faculty(data)
    print(f"Факультет с высоким средним баллом 3-го курса: {fac}")
    print(f"Пол с наивысшим средним баллом: {best_gender}, Средний балл: {best_grade}")

    # Задача 9
    result_9 = find_consecutive_students(data)
    print("Первые 5 студентов с подряд идущими табельными номерами:")
    print(result_9)
