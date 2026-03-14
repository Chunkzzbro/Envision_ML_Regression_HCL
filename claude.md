# Claude Execution Protocol

System rules

1. Always read project_task.md before executing tasks.

2. Only implement code inside src/.

3. Every module must include logging.

4. Every new feature must include a unit test.

5. All experiments must be recorded in notebooks/experimentation.ipynb.

6. Every completed task must update:

project_task.md  
documentation.md  
CHANGELOG.md

7. After validation tests pass perform git commit.

Commit format

[SPRINT X] Module name

Description
Files changed
Metrics if applicable