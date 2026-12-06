# 标签定义与时间规则

## 任务及预测起点
- 本次主任务是strict future-6h起病预测，不是旧动态state识别。
- 每个ICU stay构成最长168小时的可变长度序列，逐小时输出。hr从0开始，不要求先积累6小时历史。
- 预测起点t=forecast_origin=hour_end；T=sofa_time为沿用的唯一事件起病时间。
- hour_start按ICU入科时间推进。末尾区间可能短于1小时，不能擅自延长。
- followup_end=min(analysis_endtime,icu_outtime)。各时间组使用同一规则，不重新改变原队列纳排。

## 标签与资格
阳性计算条件：T存在，且t<T<=t+6小时。恰好6小时为阳性；T等于t不是未来阳性。
T<=t的小时为发病时/后，pre6_eligible=0。
没有未来6小时阳性事件时，需要followup_end>=t+6小时才可作为阴性；否则删失，pre6_eligible=0。
trainable_mask继承原截断规则，等于is_ignored_after_post_window==0；单独使用它不够，因为发病后的一些小时仍可能为1。
最终监督/评价资格：evaluation_eligible=(trainable_mask==1)&(pre6_eligible==1)。
仅有效小时的y_true为0/1，不可评价小时在CSV中留空，必须读为缺失值，不能补0。
pre6_label是计算中间量，在无资格小时也可能为0，不能脱离资格标记直接使用。
所有真实小时保留，共568767行；其中354847小时可评价，11543阳性、343304阴性，213920小时不可评价。
12名抽中患者没有有效监督小时，仍保留，不为扩大有效样本而额外排除或补标签。

## 原state字段与原因说明
label_paper_6h_pre_13h_post和state_label基于小时区间与[onset-6h,onset+13h)重叠，包含发病后识别窗口，不是本次评价目标。
ineligible_reason取值：eligible、insufficient_future_followup、at_or_after_onset、after_original_post_window。
原因赋值优先级依次覆盖，不能当作独立可相加的排除原因。
sofa_time、hours_to_onset、hours_since_onset、各种标签/资格、身份和分组字段均不能作为临床预测输入。

## 重要边界及限制
继承实现的阳性分支按记录的onset优先判断，没有额外强制onset<=followup_end。
已有2名早期患者共10个阳性小时的记录onset晚于ICU随访结束；按既定规则保留，未删除/重标，不能声称已增加“所有阳性起病必须在离科前”的新规则。
此外，原静态特征中的窗口汇总身高、首次重叠体重及住院诊断编码存在早期时点可用性局限，详见README.md第10节。
网络因果检查通过不等于所有原始字段均满足实时前瞻可用性；当前是既有回顾性特征定义下的时间分组实验。

## 预测与使用
y_pred=sigmoid(raw_logit)，未经校准，不是二分类标签，也没有选定报警阈值。
早期4000人的最终预测为训练内预测；参照组和两个测试组使用同一冻结模型，未参与训练/选择。
年份分组来自提供的anchor_year_group CSV，不从匿名化时间戳推算真实住院年份。
更多字段含义、训练方法、表格关联和读取示例见README.md。
