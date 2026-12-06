# NASA IMS Bearing Dataset Inspection Report

## Experiment Role Assignment
- **Primary Training Experiment**: `2nd_test` (Set No. 2) — **Bearing 1 (Channel 1, outer-race failure)**
- **Independent Evaluation Experiment**: `1st_test` (Set No. 1) — **Bearing 3 (Channels 5 & 6, inner-race defect)** and **Bearing 4 (Channels 7 & 8, roller-element defect)**
- **Discovered & Inventoried (Excluded from Training/Eval)**: `4th_test` (`4th_test/txt`, documented as Set No. 3 in Readme PDF)

## 2nd_test (Set No. 2)
- **Files**: 984 valid snapshots (Readme states 984; matches=True)
- **Shape per Snapshot**: rows=[20480], channels=[4] @ 20000 Hz
- **Bearing-to-Channel Mapping (1-based)**: `{'Bearing_1': [1], 'Bearing_2': [2], 'Bearing_3': [3], 'Bearing_4': [4]}`
- **Documented Failures**: `{'Bearing_1': 'outer_race_failure'}`
- **Timestamp Coverage**: `2004-02-12T10:32:39` to `2004-02-19T06:22:39` (163.8333 hours)
- **Intervals**: min=600.0s, median=600.0s, max=600.0s, non-10min=0, gaps>1h=0
- **Data Quality**: malformed=0, NaN=0, Inf=0, all_zero=0, zero_channel=0, flatline=0

## 1st_test (Set No. 1)
- **Files**: 2156 valid snapshots (Readme states 2156; matches=True)
- **Shape per Snapshot**: rows=[20480], channels=[8] @ 20000 Hz
- **Bearing-to-Channel Mapping (1-based)**: `{'Bearing_1': [1, 2], 'Bearing_2': [3, 4], 'Bearing_3': [5, 6], 'Bearing_4': [7, 8]}`
- **Documented Failures**: `{'Bearing_3': 'inner_race_defect', 'Bearing_4': 'roller_element_defect'}`
- **Timestamp Coverage**: `2003-10-22T12:06:24` to `2003-11-25T23:39:56` (827.5589 hours)
- **Intervals**: min=13.0s, median=600.0s, max=534333.0s, non-10min=193, gaps>1h=21
- **Data Quality**: malformed=0, NaN=0, Inf=0, all_zero=0, zero_channel=0, flatline=0

## 4th_test (Set No. 3 (extracted as 4th_test/txt from 3rd_test.rar))
- **Files**: 6324 valid snapshots (Readme states 4448; matches=False)
- **Shape per Snapshot**: rows=[20480], channels=[4] @ 20000 Hz
- **Bearing-to-Channel Mapping (1-based)**: `{'Bearing_1': [1], 'Bearing_2': [2], 'Bearing_3': [3], 'Bearing_4': [4]}`
- **Documented Failures**: `{'Bearing_3': 'outer_race_failure'}`
- **Timestamp Coverage**: `2004-03-04T09:27:46` to `2004-04-18T02:42:55` (1073.2525 hours)
- **Intervals**: min=62.0s, median=600.0s, max=27117.0s, non-10min=8, gaps>1h=4
- **Data Quality**: malformed=0, NaN=0, Inf=0, all_zero=0, zero_channel=0, flatline=0
