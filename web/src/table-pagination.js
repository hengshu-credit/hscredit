import {ref, watch} from 'vue'

export const pageSizes = [10, 20, 50, 100]

export function useTablePagination(defaultSize = 20) {
  const page = ref(1), pageSize = ref(defaultSize)
  watch(pageSize, () => { page.value = 1 }, {flush:'sync'})

  function pageRows(rows) {
    const start = (page.value - 1) * pageSize.value
    return rows.slice(start, start + pageSize.value)
  }
  return {page, pageSize, pageRows}
}
