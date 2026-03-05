# Project 2: Maternal-Fetal Medicine Outcomes Analytics — Sinai Health / BORN Ontario Style
**Target Role:** Decision Support / Clinical Data Analyst — Sinai Health System
**GitHub:** github.com/nicholasstevenr/SinaiHealth-health-data-project

## Project Overview
Built a maternal-fetal medicine outcomes analytics pipeline for Mount Sinai Hospital's high-volume obstetrics program, integrating ADT, DAD, and BORN Ontario-style perinatal registry data. The pipeline tracks obstetric quality indicators across LMRP (Labour, Maternal, and Reproductive) care, enabling quality improvement cycles aligned with PSBC (Perinatal Services BC) and Better Outcomes Registry & Network (BORN Ontario) standards.

## Business Problem
Mount Sinai Hospital is one of Canada's busiest academic obstetric programs. Clinical leadership needed a monthly quality dashboard tracking key perinatal indicators — C-section rates (primary and total), NICU admission rates, early elective delivery <39 weeks, and maternal hemorrhage — with risk adjustment for case complexity (high-risk vs. low-risk, singleton vs. multiple gestation). Trending these indicators over time with SPC charts was essential for identifying practice variation and supporting quality improvement initiatives.

## Methods & Technical Approach

### Data Sources
- BORN Ontario perinatal registry: gestational age, delivery mode (SVD, forceps, vacuum, primary C-section, repeat C-section), birth weight, NICU admission, APGAR scores, maternal age, parity, prenatal care visits
- DAD: ICD-10-CA O codes (obstetric), CCI delivery procedures, maternal postpartum hemorrhage (O72)
- ADT: delivery unit census, LOS, epidural rate

### Quality Indicators (PSBC/BORN-aligned)
1. **Primary C-section rate** — first-time C-sections / all nulliparous singleton cephalic births (NTSV rate — Robson Group 1 proxy)
2. **Total C-section rate** — all C-sections / all deliveries
3. **Early elective delivery rate** — elective deliveries <39+0 weeks without medical indication
4. **NICU admission rate** — term infants (≥37 weeks) admitted to NICU per 1,000 live births
5. **Maternal postpartum hemorrhage rate** — PPH (O72) per 100 deliveries
6. **APGAR <7 at 5 min** — per 1,000 live births (risk-adjusted)

### Analytical Methods
1. **Robson Group Classification** — stratify deliveries by 10 Robson groups; NTSV C-section rate for Group 1
2. **SPC u-chart / p-chart** — monthly trend monitoring for each indicator; UCL/LCL with ±3-sigma limits
3. **Risk-Adjusted NICU Rate** — logistic regression (gestational age, birth weight z-score, multiple gestation, maternal age, parity) → expected vs. observed NICU admissions
4. **Funnel Plot** — site-level and obstetrician-level C-section rate vs. delivery volume; 2-sigma and 3-sigma funnel limits for outlier identification

## Key Results
- NTSV (Robson Group 1) C-section rate: 26.4% (benchmark range 15–25%); identified 3 attending-level outliers above 3-sigma funnel
- Early elective delivery rate: 4.8% (target <3%); SPC signal in Month 7 (winter holiday staffing pattern)
- NICU admission rate (term infants): 18.2/1,000; expected rate 17.6 after risk adjustment (O/E ratio 1.03 — within limits)
- PPH rate: 3.1/100 deliveries; rising trend detected in SPC Month 10–12 (assignable cause: change in oxytocin protocol under investigation)
- APGAR <7 at 5 min: 6.8/1,000; consistent with provincial benchmark

## Tools
Python (pandas, numpy, scipy, matplotlib, statsmodels), BORN Ontario indicator framework, ICD-10-CA O-codes, Robson 10-group classification, SPC p-chart/u-chart, logistic regression risk adjustment, funnel plot, PHIPA-compliant simulation

## Files
- `project2_maternal_fetal_outcomes.py` — full pipeline
- `Project2_MaternalFetal_OutcomesAnalytics_Writeup.md` — this document
