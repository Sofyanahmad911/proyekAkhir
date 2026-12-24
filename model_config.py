RANDOM_STATE = 42

MODEL_FEATURES = [
    "Application_mode",
    "Application_order",
    "Course",
    "Previous_qualification",
    "Daytime_evening_attendance",
    "Tuition_fees_up_to_date",
    "Debtor",
    "Scholarship_holder",
    "Age_at_enrollment",
    "Previous_qualification_grade",
    "Admission_grade",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
]

CATEGORICAL_FEATURES = [
    "Application_mode",
    "Application_order",
    "Course",
    "Previous_qualification",
    "Daytime_evening_attendance",
    "Tuition_fees_up_to_date",
    "Debtor",
    "Scholarship_holder",
]

NUMERIC_FEATURES = [
    feature for feature in MODEL_FEATURES if feature not in CATEGORICAL_FEATURES
]

COURSE_LABELS = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

APPLICATION_MODE_LABELS = {
    1: "First phase - general contingent",
    2: "Ordinance No. 612/93",
    5: "First phase - special contingent (Azores)",
    7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99",
    15: "International student (bachelor)",
    16: "First phase - special contingent (Madeira)",
    17: "Second phase - general contingent",
    18: "Third phase - general contingent",
    26: "Ordinance No. 533-A/99, item b2",
    27: "Ordinance No. 533-A/99, item b3",
    39: "Over 23 years old",
    42: "Transfer",
    43: "Change of course",
    44: "Technological specialization diploma holders",
    51: "Change of institution/course",
    53: "Short cycle diploma holders",
    57: "Change of institution/course (international)",
}

PREVIOUS_QUALIFICATION_LABELS = {
    1: "Secondary education",
    2: "Higher education - bachelor's degree",
    3: "Higher education degree",
    4: "Higher education - master's",
    5: "Higher education - doctorate",
    6: "Frequency of higher education",
    9: "12th year not completed",
    10: "11th year not completed",
    12: "Other - 11th year",
    14: "10th year",
    15: "10th year not completed",
    19: "Basic education 3rd cycle",
    38: "Basic education 2nd cycle",
    39: "Technological specialization course",
    40: "Higher education degree (1st cycle)",
    42: "Professional higher technical course",
    43: "Higher education master's (2nd cycle)",
}
