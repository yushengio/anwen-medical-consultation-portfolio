# 处方审核规则数据

可通过 `PRESCRIPTION_RULES_FILE` 指定受控 UTF-8 JSON 规则文件，内容包含 `drugs` 和 `interactions`。药品记录可包含名称、别名、成分、类别和剂量条件；相互作用记录需包含药品对、状态与来源。允许的相互作用状态为 `contraindicated` 和 `verified_compatible`。缺少规则时结果保持“数据不足”，不依靠模型常识补齐。

仓库中的 `data/prescription/dailymed-sample-v1.json` 是工程样例，记录其公开出处、版本和适用边界。样例不是完整药品库，也没有经过本地药师审核；部署时默认不启用，不能作为患者用药建议。

处方审核接口按证据返回逐项状态。医生可提交审核结果中明确确认的风险；禁忌项会阻止提交。该功能只验证已配置规则，不替代医生或药师审方。

导入样例数据：

```bash
python -m scripts.import_prescription_catalog --source data/prescription/dailymed-sample-v1.json --output output/catalog-new.json
```
