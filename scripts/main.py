# This is what runs all our stuff 
# This show data we have other files that draw and calculate stuff this just runs everything

import cleaning

# The columns we're dropping from the main dataset for the screening version
cols_to_drop = [
    # Ultrasound workup
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)",
    "Endometrium (mm)",
    # Blood & hormone lab workup
    "Hb(g/dl)",
    "I   beta-HCG(mIU/mL)",
    "II    beta-HCG(mIU/mL)",
    "FSH(mIU/mL)",
    "LH(mIU/mL)",
    "FSH/LH",
    "TSH (mIU/L)",
    "AMH(ng/mL)",
    "PRL(ng/mL)",
    "Vit D3 (ng/mL)",
    "PRG(ng/mL)",
    "RBS(mg/dl)",
    # IDs and non-screening / off-target columns
    "Sl. No",
    "Patient File No.",
    "Blood Group",
    "Pulse rate(bpm)",
    "RR (breaths/min)",
    "Marraige Status (Yrs)",
    "Pregnant(Y/N)",
    "No. of aborptions",
    # Optional subjective/lifestyle items
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Hair loss(Y/N)",
    "Reg.Exercise(Y/N)",
]

# The files we're using (using '../' since the script is in a subfolder)
cleaned_file = "../PCOS_data_cleaned.csv"
screening_file = "../PCOS_data_screening.csv"
uncleaned_file = "../PCOS_data_without_infertility.csv"

# Only for if the screening and cleaned file don't exsist; otherwise unneccary
cleaning.show_data_shape(cleaned_file, uncleaned_file)
df_clean, df_screening = cleaning.clean_data(uncleaned_file, cleaned_file, screening_file, cols_to_drop)
cleaning.show_data_shape(cleaned_file, uncleaned_file)
X_tr, X_te, y_train, y_test, prep = cleaning.split_data(df_screening)