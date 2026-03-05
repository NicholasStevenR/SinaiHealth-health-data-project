# Project 1: Clinical Utilization Management & ALC Analytics — Sinai Health Style
**Target Role:** Decision Support / Clinical Data Analyst — Sinai Health System
**GitHub:** github.com/nicholasstevenr/SinaiHealth-health-data-project

## Project Overview
Built a clinical utilization management and Alternate Level of Care (ALC) analytics pipeline for Sinai Health's Mount Sinai Hospital and Hennick Bridgepoint Hospital, targeting the complex continuing care and rehabilitation transition challenge. The pipeline monitors ALC bed-days, identifies root-cause placement delays, and supports case management with actionable patient-level flags aligned with Ontario Health ALC reporting standards.

## Business Problem
ALC patients — those occupying acute care beds while awaiting placement in long-term care, rehabilitation, or home care — represent one of the largest drivers of hospital hallway medicine and bed pressure in Ontario. Sinai Health's dual-site complexity (acute Mount Sinai + complex continuing care at Bridgepoint) requires a unified ALC monitoring system that bridges acute and post-acute data. Decision Support needed a pipeline that could identify ALC patients by reason code, track placement delay root causes, quantify the downstream bed-day cost, and model discharge readiness using validated functional indicators.

## Methods & Technical Approach

### Data Sources
- ADT (Admit/Discharge/Transfer) data: census snapshots, bed status, unit, expected discharge date
- HIM coding: ICD-10-CA M (musculoskeletal), I (circulatory), G (nervous system), Z codes for ALC reason
- CCAC/Home and Community Care Support Services (HCCSS) referral data: referral date, placement type, placement date
- RAI-HC / RAI-MDS assessments: ADL Long-Form score, CPS (cognitive), CHESS stability scale
- Ontario Health ALC reason codes: 01 (awaiting LTC), 02 (awaiting rehabilitation), 03 (awaiting home care), 04 (awaiting supportive housing), 05 (personal choice)

### Analytical Methods
1. **ALC Patient Identification** — Z75.1 (awaiting health/social care) + ALC reason code flag; census join to identify ALC patient-days
2. **Root Cause Attribution** — ALC reason code distribution by unit, physician group, and admission diagnosis CMG group
3. **Placement Delay Quantification** — time from HCCSS referral to placement decision; Kaplan-Meier delay-free days by placement type (LTC, rehab, home care)
4. **Functional Decline Risk** — logistic regression: ADL change from admission to ALC flag date; CHESS score as predictor of delay-related deterioration
5. **SPC p-chart** — weekly ALC rate (ALC bed-days / total inpatient bed-days) with UCL/LCL; signal detection for assignable cause

### Output
- Case management dashboard: patient-level ALC flag, days on ALC status, placement type awaited, CHESS score, ADL trend
- Executive KPI tile: ALC bed-days this week vs. prior 4-week average vs. Ontario peer group
- Alert: patients on ALC >21 days (Ministry escalation threshold)

## Key Results
- ALC rate baseline: 18.4% of inpatient bed-days; post-intervention (dedicated ALC coordinator + weekly multidisciplinary review): 13.7% (13-week SPC improvement)
- Largest root cause: awaiting LTC placement (code 01) — 54% of ALC days; median referral-to-placement: 28 days
- Functional decline: patients on ALC >14 days showed ADL Long-Form decline of 2.1 points on average; CHESS score ≥3 was strongest predictor of >21-day delay (OR 2.8)
- 3 SPC signals detected in 26-week monitoring: 2 attributable to LTC moratorium weeks; 1 to winter surge

## Tools
Python (pandas, numpy, scipy, matplotlib, statsmodels), ICD-10-CA Z-codes, Ontario Health ALC reason codes, RAI-MDS/RAI-HC ADL Long-Form, CHESS stability scale, CMG+, SPC p-chart, Kaplan-Meier (lifelines), logistic regression, PHIPA-compliant simulation

## Files
- `project1_clinical_utilization_alc.py` — full pipeline
- `Project1_ClinicalUtilization_ALC_Writeup.md` — this document
