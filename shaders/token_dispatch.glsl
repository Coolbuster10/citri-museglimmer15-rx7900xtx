// One dispatch dimension runs over the prompt positions.
void main() {
#ifdef PROMPT
    token = gl_WorkGroupID.y;
#ifdef STRIDED
    select_token();
#endif
#endif
    execute_token();
}
