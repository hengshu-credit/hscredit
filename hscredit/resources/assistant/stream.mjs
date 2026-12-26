// 只转发生成的答复正文。思考内容、内部协议和工具参数不通过正文通道输出。
export function apply(ctx) {
  ctx.on('agent/assistant-stream', ({frame}) => {
    if (frame.type === 'chunk' && frame.chunk.type === 'text-delta' && frame.chunk.text) {
      process.stdout.write(JSON.stringify({
        jsonrpc: '2.0', method: 'hscredit.answer', params: {text: frame.chunk.text}
      }) + '\n')
    }
  })
}
