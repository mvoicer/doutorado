# CLAUDE.md

## Contexto do projeto
Este repositório implementa o método descrito em Alves, Meneghini, Gaspar-Cunha
e Guimarães, "Machine Learning-Driven Approach for Large Scale Decision Making
with the Analytic Hierarchy Process" (Mathematics, 2023): AHP escalável com
aprendizado online das preferências do decisor. Trabalho atual: retomar o
código, otimizá-lo, validar as recomendações contra a teoria do AHP, e avaliar
uma extensão futura incorporando robust ordinal regression (ROR) para decisão
em grupo (base: Guo, Słowiński et al., Computers & Operations Research, 2026).

Ponto de entrada: `main.py`, que chama `run_recommender()` de
`run_recommender.py`. Parâmetros atuais: `mcdm_method='AHP'`,
`ml_method='rf'` (random forest, implementado em `ml_models.py`),
`similarity_measure='euclidean'`, `initial_recomm='cluster'`.

## Guardrails gerais
- Branch de trabalho: `research/ahp-scalable-ror`. Nunca sobrescrever código
  sem commit prévio.
- Fixar seeds em qualquer etapa estocástica (ML, GA) para reprodutibilidade.
- Antes de rodar qualquer experimento estimado em mais de alguns minutos, ou
  buscas de hiperparâmetros extensas, avisar o tamanho estimado da busca e
  esperar confirmação antes de executar.
- Toda alteração de hiperparâmetro ou método deve ser reportada com o
  resultado da versão anterior lado a lado — nunca só o número novo isolado.
- Nunca reportar números, métricas ou resultados que não tenham sido
  efetivamente executados e vistos no output. Se um experimento falhar ou não
  rodar, dizer isso explicitamente em vez de estimar ou extrapolar.

## Controle de versão e arquivos de resultado
- Não gerar nem commitar logs brutos de execução (`.log`/`.err` por
  configuração testada) — já cobertos pelo `.gitignore`
  (`experiments/*.log`, `experiments/*.err`).
- Ao final de cada fase, consolidar os resultados relevantes em um único
  arquivo (`experiments/resultados_faseN.md` ou `.json`), com as métricas e
  comparações necessárias. É só esse arquivo consolidado que deve ser
  commitado.
- Commitar ao final de cada fase, com mensagem indicando a fase e um resumo
  do que mudou.

## Separação de papéis (subagentes)
- Não implementar uma melhoria e validar se ela é teoricamente correta na
  mesma linha de raciocínio. A validação teórica (consistência com o AHP)
  deve usar o subagente `validador-ahp`, que recebe apenas outputs/
  recomendações — nunca o código ou o raciocínio de implementação.
- Usar `implementador-otimizador` para diagnóstico, profiling e otimização
  do pipeline.
- Usar `pesquisador-metodos` para explorar métodos MCDM alternativos e
  avaliar algoritmo genético como alternativa ao random forest, sem
  implementar.
- Usar `pesquisador-ror` apenas depois que o pipeline estiver otimizado e
  validado, e só com aprovação explícita antes de qualquer protótipo.

## Checkpoints
Parar ao final de cada fase e reportar o que foi feito e o que foi
encontrado, aguardando confirmação antes de seguir para a próxima —
especialmente antes de qualquer trabalho envolvendo ROR, que é uma frente de
pesquisa nova, não uma extensão incremental.