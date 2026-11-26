// 透视接口按 30 行、12 列返回聚合结果。每个显示页落在一个完整的取数窗口内。
export const pivotRowSizes = [10, 15, 30]
export const pivotColumnSizes = [4, 6, 12]

export function pivotWindow(rowPage, columnPage, height, width) {
  const row = (rowPage - 1) * height, column = (columnPage - 1) * width
  return {page:Math.floor(row/30)+1, columnPage:Math.floor(column/12)+1,
    rowStart:row%30, columnStart:column%12, height, width}
}

export function slicePivot(data, {rowStart, columnStart, height, width}) {
  const rows = values => values.slice(rowStart, rowStart+height)
  const columns = values => values.slice(columnStart, columnStart+width)
  return {...data, row_keys:rows(data.row_keys), column_keys:columns(data.column_keys),
    values:rows(data.values).map(columns), row_totals:rows(data.row_totals), column_totals:columns(data.column_totals)}
}
