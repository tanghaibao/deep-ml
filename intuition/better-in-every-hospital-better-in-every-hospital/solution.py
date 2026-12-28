import numpy as np

def treatment_effect(hospitals):
    # hospitals: one row per hospital, [treated_recovered, treated_total, untreated_recovered, untreated_total] (a list of lists)
    # return how much the treatment changes the recovery rate, e.g. 0.1 for 10 points better, -0.1 for worse
    hospitals = np.array(hospitals)
    treat_effect = hospitals[:, 0] / hospitals[:, 1] - hospitals[:, 2] / hospitals[:, 3]
    hospital_total = hospitals[:, 1] + hospitals[:, 3]
    weight = hospital_total / hospital_total.sum()
    return (treat_effect * weight).sum()
