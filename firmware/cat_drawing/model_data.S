/* Embeds the exported model in flash. */
    .section .rodata.model_data, "a"
    .global model_data
    .balign 4
model_data:
    .incbin MODEL_PATH
