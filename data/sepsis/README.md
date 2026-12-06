# MIMIC时间分组预测数据：使用说明

## 0. 交付范围
本包共8个文件：任务清单要求的5个必需文件，加上实际模型输入表、最终评价表和本详细说明。没有删除小时数据、改变标签/概率或重新训练。
核心交付为8000名患者的时间分组、早期训练的单一冻结模型，以及逐小时特征/标签/概率。
它不是完整模型复现包，也没有开展漂移检测、SHAP、校准器拟合、事件级评价、bootstrap或模型更新。
静态特征的时点可用性及继承标签边界仍需披露，不能将网络因果检查通过等同于所有临床输入均满足实时前瞻可用性，详见第10节。

## 1. 文件清单：5个必需文件和3个补充文件
1. patient_stay_manifest.csv：患者、ICU stay、时间组、结局、纳入标记及有效小时数量。
2. hourly_features_labels.csv：小时级主表，包含原始临床特征、时间索引、标签和同一冻结模型的raw_logit/y_pred。没有另设概率文件。
3. cohort_summary.csv：5个年份组的样本量、stay数、阳性率、小时数分布，以及各特征缺失率和覆盖率。
4. feature_dictionary.csv：64个原始临床特征的含义、单位、来源、聚合方式、原始/模型缺失规则及输入处理说明。
5. label_definition.md：独立标签定义、预测起点、资格/删失规则及已知标签边界。
6. hourly_model_inputs.csv：额外保留的实际模型输入表，包含标准化动态值、missing、delta和静态编码，与原始特征表明确区分。
7. model_metrics.csv：额外保留的冻结模型在参照组和两个测试组上的基本评价。
8. README.md：本详细说明，解释全部95个主表字段、分组/训练、模型输入、文件关联、使用示例和已知限制。

## 1.1 cohort_summary.csv如何读
每行一个anchor_year_group。保留原汇总的17列，另汇入128个特征缺失率/覆盖率列，总计145列。
patients/stays/hourly_rows分别是患者数、stay数、真实小时记录数；eligible_hours/positive_hours是本次可评价小时数与阳性小时数。
patient_sepsis_rate/stay_sepsis_rate是患者/stay级事件比例；pre6_prevalence是有效小时阳性比例，分母不同，不得混用。
hours_per_patient_mean/median/min/max基于患者累计真实小时数；同一患者多个stay相加可以超过168小时。
eligible_patients和patients_without_eligible_hours分别统计贡献有效监督小时的人数和未贡献者。
dynamic_hour__变量名__missing_rate / observed_rate：该时间组全部真实小时上的模型missing率/有效观测率，包含固定临床界限清理后的缺失，不仅是CSV空值率。
static_stay__变量名__missing_rate / observed_rate：该时间组全部纳入stays上的静态特征缺失率/覆盖率，不是把静态值按小时重复后计算的比例。
所有rate均为0到1的小数，不是百分数。原数量/比例字段和汇入的缺失率均直接取自既有结果，没有重新选择口径或调整数值。
这些缺失率用于队列描述，没有拟合新的填补统计或利用后期数据训练模型。

## 1.2 feature_dictionary.csv新增的规则列
原8列保持原值：feature、feature_zh、category、unit、source_table、source_column_or_itemid、aggregation_rule、notes。
新增raw_missing_rule、model_missing_rule、model_input_rule、clinical_lower_bound、clinical_upper_bound、summary_rate_unit。
临床清理界限来自既有训练代码，是工程清理界限而非临床正常参考区间。未提供单位的变量不自行推测单位。
该字典解释64个临床变量；另外31个身份、标签、资格、分组、预测字段见下文，不属于预测输入。

2. hourly_features_labels.csv：一行是什么
共568767行、95列，涉及8000名患者和9976个ICU stays。患者数不等于stay数，也不等于小时记录数。
一行对应某次ICU stay内的一个真实小时区间；没有把batch padding作为真实数据导出。
hr从0开始。hour_start从ICU入科时刻推进，不一定是自然时钟的整点；forecast_origin=hour_end。
单个stay最多168个小时区间，但同一患者可有多个stay，累计小时数可以超过168。
末尾9211个区间不足一小时，hour_end被随访结束截断，不应强行延长或补造数据。
同一患者或stay的多行并非独立样本；后续统计方法应明确处理这种相关性。
唯一联合键：subject_id + hadm_id + stay_id + hr。patient_stay_manifest.csv按stay_id与小时表多对一关联。
95列构成：52个动态值 + 12个静态临床变量 + 31个身份/时间/标签/分组/预测字段。后31列不是模型临床输入。
不要把整张表直接作为X训练新模型，其中包含sofa_time、标签、未来时间差等明确的泄漏字段。
“原始”指现有导出的小时聚合值，不是逐条实验室/监护仪记录，也不是已经按本轮训练参数清理、标准化的值。
51个动态变量按小时取中位数，urine_output按小时求和。缺少记录时保留空值，而不是默认填0。
静态值在同一个stay的各小时重复，不能把重复值误当成每小时新测量。

3. 时间分组和实际数量
按提供CSV的anchor_year_group分组。不能根据匿名化hour_start的年份反推或覆盖这些分组。
年份组 | 患者数 | stay数 | 全部小时 | 可评价小时 | 阳性小时 | 可评价小时阳性率

2008 - 2010 | 2288 | 3312 | 173974 | 101710 | 4200 | 4.129387%

2011 - 2013 | 1712 | 2084 | 117077 | 69324 | 2736 | 3.946685%

2014 - 2016 | 1500 | 1783 | 98821 | 60311 | 2113 | 3.503507%

2017 - 2019 | 1250 | 1446 | 89516 | 60259 | 1339 | 2.222075%

2020 - 2022 | 1250 | 1351 | 89379 | 63243 | 1155 | 1.826289%

合计可评价小时：354847；其中阳性：11543；阴性：343304；不可评价：213920。
early=2008-2010与2011-2013合计4000人；control=2014-2016的1500人；test1与test2各1250人。
control表示时间参照组，组内既有sepsis stays也有非sepsis stays，不是病例对照研究中的纯阴性对照。
各年份组内按患者是否有sepsis stay分层随机抽样，种子42，保留本组原有结局比例近似不变；不是各期强行统一阳性率。
保留抽中患者原队列内全部stays，患者不跨集合。12名抽中患者没有任何可评价小时，仍保留，不为了监督样本量额外排除。

4. 全部31个非临床字段解释
以下列主要服务于关联、分组、标签审核及结果使用，不能直接加入临床输入X。

subject_id
  患者ID。同一患者可能有多个住院和ICU stays。患者级分组/抽样以此为单位。身份信息，非模型输入。

hadm_id
  住院ID。一次住院可以有多个ICU stays。身份信息，非模型输入。

stay_id
  一次ICU stay的ID，是本次序列建模单位。不同stay不能连成同一条时间序列。

hr
  从ICU入科开始的小时序号，从0开始；hr=0是第一个小时区间，不是第0次患者预测。用于排序/关联，不是本次临床输入列。

hour_start
  该区间开始时间。沿原ICU入科时刻按小时推进，不一定是整点。

hour_end
  该区间结束时间，也是本次预测起点；最后一个区间可以短于1小时。

sofa_time
  沿用的脓毒症起病时间。无该事件时为空。仅用于标签/审核，禁止作为预测输入。

is_sepsis
  stay级事件标记：1为该stay有记录的脓毒症事件，0为没有；不是逐小时future-6h标签。

onset_within_7d
  原队列起病是否位于ICU入科后7天内的标记，属于结局信息，不能作为输入。

hours_to_onset
  (sofa_time-hour_end)/3600；无onset时为空。可以为负，属于未来结局信息，不能作为输入。

hours_since_onset
  (hour_start-sofa_time)/3600；无onset时为空。注意它以hour_start为参照，不是hours_to_onset的简单相反数。不能作为输入。

sepsis_state
  原导出的可读状态：control_no_sepsis、pre_onset、warning_window_pre6h、post_onset_0_13h、post_onset_after13h。仅辅助审核，不是本次y_true。

label_paper_6h_pre_13h_post
  旧动态state标签，小时区间与[onset-6h,onset+13h)重叠时为1，包含发病后的识别窗口。禁止拿它评价本次future-6h模型。

is_ignored_after_post_window
  原窗口截断标记：hour_start>=onset+13h时为1。用于保留/解释旧规则。

has_any_dynamic_data
  原提取阶段该小时是否有任何动态变量数据的标记，不代表52项均有观测，也不代表均在临床清理范围内。不是本次预测输入。

anchor_year_group
  分组CSV提供的年份组。五种取值用于患者分组，不从匿名化时间戳推算真实年份，也不输入模型。

role
  early=早期开发及最终重训患者；control=2014-2016参照组；test1=2017-2019；test2=2020-2022。control不是非脓毒症标签。

development_split
  记录早期开发时的train/val划分；后期为control/test1/test2。最终模型用全部early重训，因此此列为val的早期预测也不是最终模型独立验证。

forecast_origin
  预测起点，等于hour_end。判定未来6小时目标时使用这个时刻。

followup_end
  min(analysis_endtime,icu_outtime)，用于判断未来6小时是否有完整可观察随访。不是输入。

trainable_mask
  沿用原state截断规则，等于is_ignored_after_post_window==0。单独为1不代表本次pre6可评价，发病后的部分小时也可能为1。

pre6_label
  标签构造函数的0/1计算结果。不合法/删失小时也可能为0，不能脱离资格标记直接当真实负例。

pre6_eligible
  严格pre6目标的资格标记。发病时/后为0；未观察到未来6h事件且不足6h随访也为0。详见标签规则。

evaluation_eligible
  最终监督和评价口径：(trainable_mask==1)&(pre6_eligible==1)。计算本次性能必须筛选为1。

state_label
  本分支按小时区间重叠重新计算的state标签，仅保留作审核；不是主任务标签，也不是输入。

y_true
  正式交付标签：合法小时为0/1，不可评价小时留空。性能计算使用本列并筛选evaluation_eligible==1。

ineligible_reason
  eligible、insufficient_future_followup、at_or_after_onset、after_original_post_window。是互斥的优先级说明，不是独立可叠加的病因分解。

raw_logit
  最终冻结模型的未校准原始输出分数，范围不限制在[0,1]，可以为负。

y_pred
  sigmoid(raw_logit)，连续[0,1]预测概率，不是0/1预测类别；未经概率校准，不应直接解释为准确的绝对临床风险。

model_name
  所有记录均为Variable-length TCN，表示同一个最终冻结模型，而非每个时间组单独选出的模型。

prediction_source
  final_refit_training_in_sample=早期4000人训练内预测；frozen_temporal_holdout=参照组/两个测试组冻结模型预测。

5. 52个动态临床变量
每行格式：字段 | 含义 | 单位 | 聚合方式 | 原始小时值空缺率 | 建模清理范围。
空缺率是在全部568767条导出小时上统计，未排除不可评价小时，不能与仅有效小时的缺失率混为一谈。
清理范围仅说明训练前判断missing的既定界限，不代表本CSV已删掉越界值；不是临床参考区间。单位空缺时按字典如实注明，不自行猜测。

sbp | 收缩压 | mmHg | 小时中位数 | 13.4234% | [40, 300]

dbp | 舒张压 | mmHg | 小时中位数 | 13.4394% | [20, 200]

map | 平均动脉压 | mmHg | 小时中位数 | 13.4164% | [30, 250]

heart_rate | 心率 | beats/min | 小时中位数 | 7.9468% | [20, 250]

respiratory_rate | 呼吸频率 | breaths/min | 小时中位数 | 9.5860% | [1, 80]

spo2 | 血氧饱和度 | % | 小时中位数 | 10.1131% | [50, 100]

temperature | 体温 | degC | 小时中位数 | 73.1189% | [25, 43]

ph | pH | 无量纲 | 小时中位数 | 95.1047% | [6.6, 7.8]

po2 | 氧分压 | mmHg | 小时中位数 | 95.1027% | [0, 800]

pco2 | 二氧化碳分压 | mmHg | 小时中位数 | 95.1063% | [5, 200]

base_excess | 碱剩余 | mmol/L | 小时中位数 | 95.1061% | [-40, 40]

bicarbonate | 碳酸氢根 | mmol/L | 小时中位数 | 93.4595% | [2, 60]

lactate | 乳酸 | mmol/L | 小时中位数 | 97.4332% | [0, 40]

fio2 | 吸入氧浓度 | % | 小时中位数 | 89.2517% | [20, 100]

methemoglobin | 高铁血红蛋白 | % | 小时中位数 | 99.9903% | [0, 30]

ionized_calcium | 游离/离子钙 | mmol/L | 小时中位数 | 96.9629% | [0.2, 3.0]

calcium | 钙 | mg/dL | 小时中位数 | 94.1568% | [4, 20]

chloride | 氯 | mmol/L | 小时中位数 | 93.1657% | [50, 160]

potassium | 钾 | mmol/L | 小时中位数 | 92.9982% | [1.5, 10]

sodium | 钠 | mmol/L | 小时中位数 | 93.0763% | [100, 180]

magnesium | 镁 | mg/dL | 小时中位数 | 93.6728% | [0.5, 10]

phosphate | 磷 | mg/dL | 小时中位数 | 94.0913% | [0.3, 20]

glucose | 葡萄糖 | mg/dL | 小时中位数 | 80.2253% | [20, 1000]

albumin | 白蛋白 | g/dL | 小时中位数 | 99.2229% | [0.5, 7]

wbc | 白细胞 | K/uL | 小时中位数 | 93.8530% | [0, 500]

neutrophils | 中性粒细胞百分比 | % | 小时中位数 | 99.2433% | [0, 100]

lymphocytes | 淋巴细胞百分比 | % | 小时中位数 | 99.2417% | [0, 100]

bands | 杆状核中性粒细胞 | % | 小时中位数 | 99.8504% | [0, 100]

hemoglobin | 血红蛋白 | g/dL | 小时中位数 | 93.7208% | [2, 25]

hematocrit | 红细胞压积 | % | 小时中位数 | 92.8781% | [5, 75]

rdw | 红细胞分布宽度 | % | 小时中位数 | 93.8615% | [10, 40]

platelets | 血小板 | K/uL | 小时中位数 | 93.7637% | [1, 2500]

mch | 平均红细胞血红蛋白量 | pg | 小时中位数 | 93.8590% | [10, 60]

mchc | 平均红细胞血红蛋白浓度 | g/dL | 小时中位数 | 93.8569% | [20, 45]

mcv | 平均红细胞体积 | fL | 小时中位数 | 93.8583% | [50, 150]

bun | 尿素氮 | mg/dL | 小时中位数 | 93.4386% | [1, 300]

creatinine | 肌酐 | mg/dL | 小时中位数 | 93.4177% | [0.1, 50]

total_bilirubin | 总胆红素 | mg/dL | 小时中位数 | 98.5173% | [0, 70]

direct_bilirubin | 直接胆红素 | mg/dL | 小时中位数 | 99.9116% | [0, 60]

alt | 谷丙转氨酶 | IU/L | 小时中位数 | 98.5142% | [0, 70000]

ast | 谷草转氨酶 | IU/L | 小时中位数 | 98.4920% | [0, 50000]

alp | 碱性磷酸酶 | IU/L | 小时中位数 | 98.5296% | [0, 3000]

ck | 肌酸激酶 | IU/L | 小时中位数 | 99.1603% | [0, 250000]

ck_mb | 肌酸激酶MB | ng/mL | 小时中位数 | 99.1921% | [0, 1000]

troponin_t | 肌钙蛋白T | ng/mL | 小时中位数 | 99.3366% | [0, 50]

crp | C反应蛋白 | mg/L | 小时中位数 | 99.9249% | [0, 600]

ptt | 活化部分凝血活酶时间 | sec | 小时中位数 | 95.5370% | [10, 200]

inr | 国际标准化比值 | 无量纲 | 小时中位数 | 95.8301% | [0.5, 30]

fibrinogen | 纤维蛋白原 | mg/dL | 小时中位数 | 99.3400% | [20, 1500]

d_dimer | D-二聚体 | 原字典未提供，需核对后再做跨源单位比较 | 小时中位数 | 99.9654% | [0, 30000]

gcs | 格拉斯哥昏迷评分 | score | 小时中位数 | 71.4741% | [3, 15]

urine_output | 尿量 | mL | 小时总和 | 52.0672% | [0, 5000]

6. 12个静态临床变量
在同一stay内重复。共病0/1来自既有数据库编码/派生规则，不是逐小时新诊断，更不能把0解读为全面临床排除。
每行格式：字段 | 含义 | 单位/编码 | 原始聚合规则。详细来源见feature_dictionary.csv。

age | 年龄 | years | one_value_per_stay

gender | 性别 | F/M等原类别 | one_value_per_stay

icu_admission_type | ICU类型 | 原ICU类别文本 | one_value_per_stay

height_cm | 身高 | cm | median_before_7d_or_discharge

weight_kg | 体重 | kg | first_overlapping_0_7d_weight

bmi | BMI | kg/m2 | calculated

diabetes | 糖尿病 | 0/1 | binary_flag

hypertension | 高血压 | 0/1 | binary_flag

chronic_kidney_disease | 慢性肾病 | 0/1 | binary_flag

coronary_heart_disease | 冠心病 | 0/1 | binary_flag

copd | 慢阻肺 | 0/1 | binary_flag

liver_cirrhosis | 肝硬化/慢性肝病 | 0/1 | binary_flag

7. 原始特征与实际模型输入不是一回事
本包保留原始小时聚合值，可能为空，也可能有临床界限外值。训练时非有限值和界限外值也按missing处理，因此CSV非空不一定意味着模型认为有真实有效观测。
模型输入使用52个标准化动态值、52个missing通道、52个delta通道和37个训练期确定并标准化的静态编码列；这些处理后通道在hourly_model_inputs.csv中逐列保存，另含4个关联键，共197列。
普通TCN在动态missing位置将标准化value贡献置0，并显式输入missing和delta。不能把原始空值直接补0来声称复现了模型输入。
delta按stay内轨迹计算，从未观测前使用既定哨兵，最终min(delta,24)/24；每次有效观测归0，stay之间不串联。
开发阶段统计仅拟合早期3200名训练患者；最终重训统计仅拟合早期全部4000人。静态未知类别走Unknown，不借用后期类别学习。
本包包含既有样本实际送入模型的输入表，但不能仅凭这些表对新患者复现推理；新数据转换仍需另存的完整预处理参数、代码和checkpoint。
后续进行SHAP分析时，应解释真实模型输入/序列机制，而不是对这95列直接套解释器。

8. y_true、资格和删失的准确含义
令t=forecast_origin=hour_end，T=sofa_time。
阳性计算规则：T存在且t<T<=t+6小时。
当T<=t，已在起病时或之后，pre6_eligible=0，不能把这些小时当future预测样本。
没有未来6小时阳性事件时，只有followup_end>=t+6小时才有完整阴性随访；否则pre6_eligible=0。
最终evaluation_eligible=(trainable_mask==1)&(pre6_eligible==1)。只有这些小时才交付0/1的y_true；其他小时y_true留空。
pre6_label在不合法小时也可能为0，只是内部计算值，不是替代y_true的完整结局。
旧label_paper_6h_pre_13h_post/state_label定义是当前小时区间与[onset-6h,onset+13h)重叠。它允许发病后阳性，与future-6h不等价。
下面为虚构时间例子，不对应包内患者：
t=12:00、onset=15:00：未来6小时阳性。
t=12:00、onset=18:00：恰好6小时，仍阳性。
t=12:00、onset=12:00：不是future-positive，应排除。
t=12:00、无未来6小时onset、随访至18:00：合法阴性。
t=12:00、无未来6小时onset、随访至16:00：随访不足，y_true为空，不是阴性。
阳性分支在继承实现中优先判断记录的onset，不额外强制onset<=followup_end。这导致已知2名早期患者共10个阳性小时的边界问题，见第10节。不能把这批数据描述为额外实施了“起病必须发生在离科前”的新标签协议。
ineligible_reason的赋值有优先级：先不足随访，再覆盖起病时/后，最后覆盖原post-window之后。原因计数如下，不能把它们当成互相独立的排除标准数量：

eligible: 354847

after_original_post_window: 130169

insufficient_future_followup: 54771

at_or_after_onset: 28980

9. 模型训练、最终概率与model_metrics.csv
仅比较Variable GRU-D-style与Variable-length TCN，均从头训练；没有使用主线旧模型权重或包含后期患者的拟合统计。
早期4000人按年份及患者结局分层拆为3200训练、800验证，种子42。
每种架构40个Optuna TPE trial：GRU-D-style 22个完整+18个正常剪枝；TCN 30个完整+10个正常剪枝。无失败模型被静默删掉。
每架构前三组配置用42/2026/777三种子确认（相同seed42结果复用）。选择指标依次为平均验证raw AUPRC、平均AUROC、更小AUPRC标准差、更少参数。
获胜配置为TCN trial0038：hidden=128，3个残差块，kernel=5，dilation=1/2/4，dropout=0.1096939087，learning_rate=0.00292672654，weight_decay=2.3068158357e-7，token budget=8192。
weighted BCE的pos_weight为训练有效小时负/正比例的0.5倍；AdamW、小时加权损失、梯度裁剪1.0、混合精度。
该配置三种子开发验证平均AUROC=0.8438439609，平均AUPRC=0.3006873921，AUPRC标准差=0.0008551499。
三个最佳epoch为12/12/11，中位数12。最终只用早期4000人重拟合预处理并从头固定训练12轮，seed42，不看后期结果决定停训或换模型。
序列管线每stay输入真实长度，但TCN卷积理论感受野为1+2*(5-1)*(1+2+4)=57个时间步（包含当前步）。不能声称每个输出的卷积分支都直接使用全部168小时。delta与静态分支是另行处理的通道。
每个真实小时均导出logit/概率，包括不可评价小时。后者的概率不能被拿来宣称future-6h识别成功。
y_pred是连续sigmoid分数，没有拟合校准器，也没有选报警阈值。不能默认0.5是已验证的临床阈值，不能把高分直接等同于临床诊断。
CSV保存精度下，raw_logit与y_pred重新计算可能有微小浮点差异，不应靠逐字符相等判断概率是否匹配。
model_metrics.csv仅包含control/test1/test2：n为可评价小时数，positive为阳性小时数，prevalence=positive/n；AUROC和AUPRC基于raw输出，AUPRC使用average_precision_score定义，不是PR点的简单梯形面积。
早期最终预测都是训练内预测；开发800人验证指标属于之前3200人训练的候选模型，不能转称最终4000人重训模型的独立验证成绩。
两次测试的较低AUPRC已如实保留，没有基于它们再换checkpoint或调参。

role | n | positive | prevalence | raw AUROC | raw AUPRC

control | 60311 | 2113 | 3.503507% | 0.8440354335 | 0.2877442704

test1 | 60259 | 1339 | 2.222075% | 0.7920113512 | 0.1050759102

test2 | 63243 | 1155 | 1.826289% | 0.7856675708 | 0.0758368396

10. 必须披露的限制，不能只看“已通过检查”
10.1 标签边界：2名早期患者共10个阳性小时的记录onset晚于ICU随访结束。沿用既定v2.3正例优先逻辑，未删除/重标。该问题属于数据标签语义边界，不能用网络因果测试来消除。
10.2 静态变量前视风险：已真实核对原始提取SQL。height_cm使用h.charttime<analysis_endtime的身高中位数，没有为每个预测小时额外限制到该hour_end；weight_kg使用与分析窗口重叠的第一条体重，其记录可能晚于早期小时；bmi继承这些值。
部分共病由同次住院的diagnoses_icd/charlson按hadm_id连接，没有逐小时已知时间门槛。因此它们不是已证明在入科即知的纯基线变量。编码为0也不是已全面排除疾病。
这意味着：网络的左向因果卷积/未来动态输入扰动检查通过，不等于端到端所有临床特征均满足实时前瞻可用性。当前结果应表述为在既有回顾性特征定义下的时间分组实验，不应无条件声称完全无未来信息风险或直接临床部署性能。
本次只补充说明，没有擅自更改既定输入、模型或预测。是否另做仅使用时点前已知静态信息的修正实验，需要单独确定方案；不能根据当前test结果偷偷重选模型。
10.3 分组并非实际日历住院年逐条核验：anchor_year_group是给定患者分组，匿名化时间戳不能代替它。
10.4 本包包含Rmd五项必需文件及三个关键补充文件，是分析交付，不包含完整代码、checkpoint和拟合对象。它覆盖特征-标签-概率交付，不代表已完成Rmd后续漂移、SHAP、校准、更新模块。
10.5 特征分布研究应预先固定分析总体：全部小时或可评价小时；原始空缺或清理后missing；小时等权或患者等权。不能因为不同口径得到不同结果而任意切换。
10.6 患者内小时与多个stay存在相关性。本轮未做统计显著性或相关性调整，不能将这里的逐小时点估计当作已完成独立样本推断。

11. patient_stay_manifest.csv、feature_dictionary.csv的补充说明
patient_stay_manifest.csv共9976行，每行一个stay。subject_id/hadm_id/stay_id与小时表相同；icu_intime/outtime为入/出科；analysis_endtime为原分析窗口结束。
los_hours是实际ICU时长，analysis_hours是原分析网格计数，不能把末尾部分小时当成完整时长。n_hours_with_data与max_consecutive_no_data_hours来自原队列质量筛查。
n_real_hours为导出的实际区间数；n_pre6_eligible是最终evaluation_eligible小时数；n_pre6_positive是其中阳性数。
included_in_sample=1表示本次被抽取；original_cohort_inclusion_preserved表示保留原队列纳入状态。这里不含未抽中的患者或原数据库被排除者的完整清单，不能据此重建全部原始纳排流程。
按患者去重后才是8000人。跨表关联推荐先验证patient_stay_manifest的stay_id唯一，再做many-to-one join，避免多对多扩增行数。
feature_dictionary.csv保留原包raw_feature_dictionary.csv的全部原字段，并新增缺失规则等说明列：feature=英文列名，feature_zh=含义，category=类别，unit=单位，source_table/column=来源，aggregation_rule=聚合，notes=备注。
该字典的来源单位有空缺时不应自行猜测；缺失/标准化细节见第7节，完整参数另在复现包中。

12. R读取示例
主CSV解压后约261 MB，UTF-8编码。建议R/Python直接读取，避免Excel重新保存导致时间字段、空值或数字表示变化。
以下示例需要已安装data.table；在解压目录运行：

library(data.table)
h <- fread("hourly_features_labels.csv", na.strings="", encoding="UTF-8")
s <- fread("patient_stay_manifest.csv", na.strings="", encoding="UTF-8")
dict <- fread("feature_dictionary.csv", encoding="UTF-8")
stopifnot(nrow(h)==568767L, uniqueN(h$subject_id)==8000L)
stopifnot(!anyDuplicated(h[, .(subject_id,hadm_id,stay_id,hr)]))
stopifnot(all(is.na(h$y_true[h$evaluation_eligible==0])))
eligible <- h[evaluation_eligible==1]
eligible[, .(n=.N, positive=sum(y_true), prevalence=mean(y_true)), by=role]
clinical_cols <- dict$feature
raw_clinical <- h[, ..clinical_cols]
trajectory <- h[stay_id==h$stay_id[1]][order(hr)]

注意：raw_clinical适合查看原始特征，不能直接拿去调用冻结模型；模型还需其预处理和序列构造。
13. Python重算基本指标示例
需要pandas和scikit-learn。这里仅复核已保存预测，不训练/调参：
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
h = pd.read_csv("hourly_features_labels.csv", float_precision="round_trip")
e = h.loc[h["evaluation_eligible"].eq(1)]
for role in ["control", "test1", "test2"]:
    part = e.loc[e["role"].eq(role)]
    print(role, len(part), int(part.y_true.sum()),
          roc_auc_score(part.y_true, part.raw_logit),
          average_precision_score(part.y_true, part.raw_logit))

不要以role=early的最终预测替代开发验证指标，也不要利用这些后期结果更换已冻结模型。



## 14. hourly_model_inputs.csv：实际模型输入表
本表与hourly_features_labels.csv均有568767行，使用subject_id+hadm_id+stay_id+hr一对一关联。
197列=4个关联键+52个动态value+52个动态missing+52个delta+37个静态编码。4个关联键本身不进入模型。
动态value沿用变量名（如sbp），但已经标准化；与主表同名原始变量的数值含义不同，不应直接混用或拼接后不加后缀。
动态_missing列是0/1模型缺失指示，包含缺测和临床界限外值；原始表非空仍可能对应missing=1。
动态_delta列是min(delta,24)/24，已经归一化，不是原始小时数；1代表截断后的24小时或更久，也包含首次观测前的既定情况。
static__开头的37列是静态数值、缺失标记和one-hot类别经过训练统计标准化的结果。因此static__gender_m、static__age_missing等列不一定仍是0/1。
模型输入表不是一个新的患者样本集合，也不包含新的预测。它供检查模型实际表示，或区分原始特征分布与处理后输入分布。
没有把模型权重、环境和训练日志放进此包；这些留在完整复现归档中。后续对新患者预测，不能用本表的均值/标准差重新拟合替代冻结预处理。
静态输入列逐项列在下面，其中文含义和原始来源由主字典及本说明第6节对应：
- static__age
- static__age_missing
- static__height_cm
- static__height_cm_missing
- static__weight_kg
- static__weight_kg_missing
- static__bmi
- static__bmi_missing
- static__diabetes
- static__diabetes_missing
- static__hypertension
- static__hypertension_missing
- static__chronic_kidney_disease
- static__chronic_kidney_disease_missing
- static__coronary_heart_disease
- static__coronary_heart_disease_missing
- static__copd
- static__copd_missing
- static__liver_cirrhosis
- static__liver_cirrhosis_missing
- static__gender_f
- static__gender_m
- static__gender_unknown
- static__gender_missing
- static__icu_admission_type_cardiac_vascular_intensive_care_unit_cvicu
- static__icu_admission_type_coronary_care_unit_ccu
- static__icu_admission_type_medical_intensive_care_unit_micu
- static__icu_admission_type_medical_surgical_intensive_care_unit_micu_sicu
- static__icu_admission_type_neuro_intermediate
- static__icu_admission_type_neuro_stepdown
- static__icu_admission_type_neuro_surgical_intensive_care_unit_neuro_sicu
- static__icu_admission_type_pacu
- static__icu_admission_type_surgery_vascular_intermediate
- static__icu_admission_type_surgical_intensive_care_unit_sicu
- static__icu_admission_type_trauma_sicu_tsicu
- static__icu_admission_type_unknown
- static__icu_admission_type_missing

## 15. 哪些文件通常需要打开
日常数据分析：hourly_features_labels.csv、feature_dictionary.csv、README.md。
核对患者分组：patient_stay_manifest.csv、cohort_summary.csv。
核对标签资格：label_definition.md。
查看模型表现：model_metrics.csv。
只有研究实际模型表示/预处理时，才需要读取较大的hourly_model_inputs.csv；不必每次把所有CSV一起载入内存。
所有文件均为CSV或文字说明，无Parquet副本、单独重复预测表、历史版本、审计日志或环境清单。

## 16. 来源和完整性
前四个CSV取自按Rmd整理的版本；模型输入表和评价表取自原完整交付包。全部CSV逐字节复制，本次没有新增样本、调整指标、训练或重新预测。
前四个CSV中的队列汇总已整合既有缺失率，特征字典已增加既有处理规则；这是元数据补充，不是改动患者小时级数据。
代码、训练过程和模型文件另存，不在这个8文件分析包中重复发送。旧包未删除。
CSV SHA-256如下：
- patient_stay_manifest.csv: 93d2ae46a183e69864cec34e232ff640c3b276887b33647a18b2ed69a19a5049
- hourly_features_labels.csv: 0a7a8b5a243c79b3489f42335c158f017e82d1aacdeb034bdf8dee7dab24b2ce
- cohort_summary.csv: 9058ee64eef2a248696fe1e3ea2605073a20ef983f3fe95a07d7807a9f929c74
- feature_dictionary.csv: b6c8e9d2c26a921846a17d12f75cbe70ddc1ae5bd3757e47d0fab2c9aa69d934
- hourly_model_inputs.csv: 0d5e39c722f8d4267535651930d853321cb6d5bb881fa3a12b9300f5cb6c9639
- model_metrics.csv: 098f4071dec1c44272dca4e478a5b779757e0ac41af3774998e7cb2955f815ac

含MIMIC研究数据，仅限已授权项目范围内使用。
