# 战斗牌序验证

从训练仓库根目录运行，默认使用同级的 `slaythespire_env` 模拟器源码。

```bash
cmake -S experiments/combat_card_order -B .local-validation/combat_card_order -DCMAKE_BUILD_TYPE=Release
cmake --build .local-validation/combat_card_order --config Release --target combat_card_order
```

运行 `.local-validation/combat_card_order/combat_card_order`。Visual Studio 生成器的可执行文件位于 `.local-validation/combat_card_order/Release/`。环境仓库路径不同时，在配置命令中传入 `-DSTS_ENV_DIR=/path/to/slaythespire_env`。

Windows 上也可以在 x64 Native Tools Command Prompt 中用 Ninja 构建并运行。

```bat
cmake -S experiments/combat_card_order -B .local-validation/combat_card_order_ninja -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build .local-validation/combat_card_order_ninja --target combat_card_order
.local-validation\combat_card_order_ninja\combat_card_order.exe
```

- 在合成战斗状态中，以相反顺序执行两次头槌选牌结算，验证完整公开观测和合法动作掩码相同，实际下一张牌不同。
- 让相同的两张牌以相反顺序进入弃牌堆，比较配对洗牌种子下翻出的第一张牌，同时统计跨种子的频率。

第一组检查定位观测丢失的已知牌顶信息。后续可先用公开动作和可见揭牌维护已知牌顶前缀，再用位置编码输入现有策略。第二组是受控模拟器实验，说明固定种子的具体洗牌结果会受顺序影响。跨种子频率只描述这个两张牌的例子。
