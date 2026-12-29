// 平台统一品牌文案；Logo 直接复用文档站的品牌资源。
export const BRAND = Object.freeze({
  title: '衡枢真信',
  subtitle: '鉴真伪·斟信用·衡风险·枢定策',
  product: '风控平台',
  // 助手插件使用独立的品牌文件，避免其发布依赖于工具栏选用的图标。
  logoUrl: new URL('../../docs/_static/hengshucredit_logo.svg',import.meta.url).href,
})
